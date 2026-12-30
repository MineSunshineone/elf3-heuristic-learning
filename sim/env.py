"""ELF3 500/1000 Hz policy and 1 kHz joint control, with isolated sensor packets."""
import copy
from collections import deque
from functools import lru_cache
from pathlib import Path

import mujoco as mj
import numpy as np

from policy.heuristic_walk import (CONTROL_HZ, DEFAULT_HZ, JOINTS, KD, KD_MAX, KP, KP_MAX,
                                   POSITION_LIMITS, STANCE, TORQUE_LIMITS, HeuristicWalk, Observation)
from sim.perturbations import Conditions, Disturbances, configure, set_friction

XML = Path(__file__).parent / "assets/elf3_flat.xml"
TORQUE_MAX = np.array(TORQUE_LIMITS)
ACTUATOR_HZ = 1000
DQ_STEP = 90./4095
# robot_hw.c motor_info, ordered as the 31 ELF3 axes.
PROTOCOL_KD = np.array([5, 5, 20] + [20, 20, 5, 20, 5, 5]*2 + [5]*16)
# RobotHwMessageHandler.cpp parallel_indices and parallel_joint.cpp J(0)^(-T).
PAIRS = np.array([7, 8, 13, 14, 0, 1])
PAIR_MAX = np.array([32., 32., 32., 32., 45., 45.])
MOTOR = np.zeros((6, 6))
MOTOR[:2, :2] = [[.497749433839278, .746624150758917], [-.49736699463228, .746050491948421]]
MOTOR[2:4, 2:4] = MOTOR[:2, :2]*[-1, 1]
MOTOR[4:, 4:] = [[.499869186759449, .288986873595307], [-.499869186759449, .288986873595307]]
JOINT = np.linalg.inv(MOTOR)
LOW, HIGH = np.array(POSITION_LIMITS).T
KP_CEILING, KD_CEILING = np.array(KP_MAX), np.array(KD_MAX)


def motor_gains(kp, kd):
    """Only serial motors receive MIT PD gains, after the protocol clamps."""
    p, d = np.clip(kp, 0., 500.), np.clip(kd, 0., PROTOCOL_KD)
    p[PAIRS] = d[PAIRS] = 0.
    return p, d


def quantize_dq(v):
    """Nearest 12-bit code for a +/-45 rad/s motor feedback channel."""
    return np.rint((np.clip(v, -45., 45.)+45.)/DQ_STEP)*DQ_STEP-45.


@lru_cache(maxsize=1)
def template():
    m = mj.MjModel.from_xml_path(str(XML))
    if (m.ncam or m.nsensor != 3 or m.nq != 38 or m.nu != 31 or m.opt.timestep != .002
            or m.opt.integrator != mj.mjtIntegrator.mjINT_EULER
            or not np.isclose(m.body_mass.sum(), 43.22247589)):
        raise ValueError("unexpected ELF3 dynamics or sensor layout")
    if (tuple(m.joint(i+1).name for i in range(31)) != JOINTS
            or not np.array_equal(m.actuator_trnid[:, 0], np.arange(1, 32))
            or not np.all(m.actuator_gear[:, 0] == 1)
            or not np.all(m.jnt_limited[1:] & m.jnt_actfrclimited[1:] & m.actuator_ctrllimited)
            or not np.allclose(m.jnt_range[1:], POSITION_LIMITS)):
        raise ValueError("ELF3 order or position limits changed")
    limits = np.array([100, 100, 150] + [150, 150, 50, 150, 50, 20]*2
                      + [50, 50, 25, 50, 25, 25, 25]*2 + [21, 21])
    expected = np.column_stack((-limits, limits))
    if not (np.array_equal(m.actuator_ctrlrange, expected)
            and np.array_equal(m.jnt_actfrcrange[1:], expected)
            and np.all(TORQUE_MAX <= limits)):
        raise ValueError("ELF3 torque limits changed")
    m.actuator_ctrlrange[:] = m.jnt_actfrcrange[1:] = np.column_stack((-TORQUE_MAX, TORQUE_MAX))
    m.opt.timestep = 1./ACTUATOR_HZ
    return m


class Environment:
    def __init__(self, case=Conditions(), policy=None, *, hz=DEFAULT_HZ, initial_pd=None):
        if hz not in CONTROL_HZ:
            raise ValueError("ELF3 control rate must be 500 or 1000 Hz")
        self.hz, self.dt, self.substeps = hz, 1./hz, ACTUATOR_HZ//hz
        self.case = case
        self.model = m = copy.copy(template())
        self.data = d = mj.MjData(m)
        self.effects = e = Disturbances(case, hz)
        pose, kp, kd = (STANCE,KP,KD) if initial_pd is None else initial_pd
        if np.shape((pose,kp,kd)) != (3,31) or not np.isfinite((pose,kp,kd)).all():
            raise ValueError("invalid initial PD frame")
        if (np.any(np.clip(pose,LOW,HIGH)!=pose) or np.any(np.clip(kp,0.,KP_CEILING)!=kp)
                or np.any(np.clip(kd,0.,KD_CEILING)!=kd)):
            raise ValueError("initial PD frame outside the ELF3 limits")
        configure(m, d, case, pose, e.jitter)
        self.pelvis = m.body("waist_z_link").id
        self.soles = [m.body(f"{s}_ankle_x_link").id for s in "lr"]
        self.floor = m.geom("sim_floor").id
        self.policy = policy if policy is not None else HeuristicWalk()
        self.policy.reset()
        self.tick = self.motor_tick = 0
        self.obs_tick = self.action_tick = self.imu_tick = -1
        self.delay_obs = self.delay_action = 0
        self.pending = deque()
        self.history = deque(maxlen=(e.hi+1)//2)
        self.sent = self.q_ref = np.array(pose)
        self.kp, self.kd = np.array(kp), np.array(kd)
        self.tau_ff = np.zeros(31)
        self.parallel_next = np.zeros(6)
        self.mu = (case.mu_left, case.mu_right)
        self.q, self.dq = np.empty(31), np.empty(31)
        self.quat = d.sensor("torso_quat").data
        self.gyro = d.sensor("torso_ang_vel").data
        self.accel = d.sensor("torso_lin_acc").data
        self.capacity = np.minimum(1., e.capacity)*TORQUE_MAX
        self.pair_capacity = np.minimum(1., e.capacity[PAIRS])*PAIR_MAX
        self.motor_peak = np.zeros(31)
        self.joint_peak = np.zeros((4,31))
        self.pair_peak_nm = np.zeros(6)

    def friction(self, left, right):
        set_friction(self.model, left, right)
        self.mu = left, right

    def push(self, degrees, newtons, duration):
        self.effects.push(self.tick, self.data.qpos[3:7], degrees, newtons, duration)

    def _imu(self, noise):
        error, quat = np.empty(4), np.empty(4)
        mj.mju_euler2Quat(error, noise[:3], "xyz")
        mj.mju_mulQuat(quat, self.quat, error)
        self.imu_shock = self.effects.shock.copy()
        return (tuple(quat.tolist()), tuple((self.gyro+noise[3:6]+self.imu_shock[:3]).tolist()),
                tuple((self.accel+noise[6:9]+self.imu_shock[3:]).tolist()))

    def _outer_loop(self, cmd):
        self.delay_obs, self.delay_action = self.effects.delays()
        self.obs_tick = self.tick - self.delay_obs
        reading = self.history[-self.delay_obs]
        obs = Observation(*reading, tuple(self.sent.tolist()), tuple((self.sent-reading[3]).tolist()))
        packet = self.policy.step(obs, tuple(map(float, cmd)), self.dt)
        q, kp, kd, ff = np.asarray((*packet, self.policy.tau_ff), dtype=float)
        if q.shape != (31,) or not np.isfinite((q, kp, kd, ff)).all():
            raise ValueError("invalid policy output")
        self.sent = np.clip(q, LOW, HIGH)
        self.sent[29:] = 0.
        kp, kd = np.clip(kp, 0., KP_CEILING), np.clip(kd, 0., KD_CEILING)
        ff = np.clip(ff, -TORQUE_MAX, TORQUE_MAX)
        ff[29:] = 0.
        self.pending.append((self.tick+self.delay_action, self.tick, self.sent, kp, kd, ff))
        while self.pending and self.pending[0][0] <= self.tick:
            _, self.action_tick, self.q_ref, self.kp, self.kd, self.tau_ff = self.pending.popleft()

    def _motor_loop(self):
        e, d = self.effects, self.data
        self.motor_kp, self.motor_kd = motor_gains(self.kp, self.kd)
        error = self.q_ref-self.measured_q
        pd = self.motor_kp*error - self.motor_kd*self.measured_dq
        # Parallel PD is software-side. Its gains never go into a motor packet.
        pd[PAIRS] = self.kp[PAIRS]*error[PAIRS] - self.kd[PAIRS]*self.measured_dq[PAIRS]
        self.tau_raw = e.gain*pd + self.tau_ff
        torque = np.clip(self.tau_raw, -TORQUE_MAX, TORQUE_MAX)
        requested = MOTOR @ torque[PAIRS]
        # Command calculated at this millisecond is applied at the next one.
        self.parallel_nm = self.parallel_next
        self.parallel_next = np.clip(requested*e.capacity[PAIRS], -self.pair_capacity, self.pair_capacity)
        torque *= e.capacity
        torque[PAIRS] = JOINT @ self.parallel_nm
        d.ctrl[:] = np.clip(torque, -self.capacity, self.capacity)
        # Include both 1 ms motor ticks even when telemetry runs at 500 Hz.
        for peak,value in zip(self.joint_peak,(d.ctrl,self.dq,self.q_ref-self.q,self.tau_raw)):
            np.maximum(peak,abs(value),out=peak)
        np.maximum(self.pair_peak_nm,abs(self.parallel_nm),out=self.pair_peak_nm)

    def step(self, cmd=(0., 0., 0.), recorder=None):
        """One policy tick, always one or two 1 ms physical updates."""
        m, d, e = self.model, self.data, self.effects
        for sub in range(self.substeps):
            mj.mj_step1(m, d)
            self.q[:] = d.qpos[7:]
            self.dq[:] = d.qvel[6:]
            noise = e.noise()
            self.measured_q = self.q + noise[9:40]
            v = self.dq.copy()
            v[PAIRS] = JOINT.T @ v[PAIRS]
            np.maximum(self.motor_peak, abs(v), out=self.motor_peak)
            self.motor_dq = quantize_dq(v + noise[40:])
            self.measured_dq = self.motor_dq.copy()
            self.measured_dq[PAIRS] = MOTOR.T @ self.motor_dq[PAIRS]
            if not sub:
                encoders = tuple(self.measured_q.tolist()), tuple(self.measured_dq.tolist())
                if not self.tick:
                    self.reset_sample = self._imu(noise) + encoders
                    self.history.extend([self.reset_sample]*self.history.maxlen)
                self._outer_loop(cmd)
            self._motor_loop()
            e.apply(d, self.pelvis, self.tick)
            mj.mj_step2(m, d)
            contacts = d.contact.geom
            bodies = m.geom_bodyid[contacts[contacts[:, 0] == self.floor, 1]]
            e.impact((self.soles[0] in bodies, self.soles[1] in bodies), self.motor_tick)
            if self.motor_tick % (ACTUATOR_HZ//self.case.imu_hz) == 0:
                self.held_imu = self._imu(noise)
                self.imu_source_ms = self.motor_tick
                self.imu_tick = (self.motor_tick+self.substeps-1)//self.substeps
            if not sub:
                self.history.append(self.held_imu + encoders)
                if recorder is not None:
                    recorder.record(self, cmd)
            self.motor_tick += 1
        self.tick += 1
