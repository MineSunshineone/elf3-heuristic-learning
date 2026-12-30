"""Privileged diagnostics. Row i is the state and forces at time i*dt."""
from dataclasses import asdict
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from policy.heuristic_walk import JOINTS, POSITION_LIMITS, TORQUE_LIMITS


class Telemetry:
    def __init__(self, env, ticks, *, detail=True):
        self.detail = detail
        m = env.model
        self.size = 0
        self.feet = [m.body(f"{s}_ankle_x_link").id for s in "lr"]
        self.knees = [m.body(f"{s}_knee_y_link").id for s in "lr"]
        self.torso = m.body("torso_link").id
        self.floor = m.geom("sim_floor").id
        self.normal = env.data.geom_xmat[self.floor, 2::3].copy()
        leg = np.array([m.geom(i).name.startswith(tuple(
            f"{s}_{part}" for s in "lr" for part in ("hip", "knee", "foot", "ankle")))
                        for i in range(m.ngeom)])
        robot = m.geom_bodyid != 0
        self.collision = (leg[:, None] | leg) & robot[:, None] & robot
        shapes = {k: (31,) for k in ("q_ref", "q_sent", "q", "dq", "ddq", "q_meas", "dq_meas",
                                      "kp", "kd", "tau_ff", "tau_raw", "tau", "power",
                                      "motor_dq", "motor_kp", "motor_kd", "dq_after_ms")}
        shapes.update(imu_source_ms=(), imu_shock=(6,), parallel_next=(6,))
        shapes.update(imu_quat=(4,), imu_gyro=(3,), imu_accel=(3,), parallel_nm=(6,), sole_load=(2, 2),
                      foot_force=(2, 3), push=(3,), cmd=(3,), torso_xyz=(3,), torso_R=(3, 3),
                      sole_xyz=(2, 3), foot_axis=(2, 3), knee_xyz=(2, 3), mu=(2,),
                      obs_tick=(), imu_tick=(), action_tick=(), delay_ticks=(2,), leg_collision=(), time=())
        score_keys = ("q", "foot_force", "push", "cmd", "torso_xyz", "torso_R", "sole_xyz",
                      "foot_axis", "knee_xyz", "leg_collision", "time")
        self.rows = {key: np.empty((ticks, *shape)) for key, shape in shapes.items()
                     if detail or key in score_keys}
        self.rows["time"][:] = np.arange(ticks)*env.dt
        self.foot_side = np.full(m.ngeom, -1, dtype=int)
        for side, foot in enumerate(self.feet):
            self.foot_side[m.geom_bodyid == foot] = side
        self.pyramid = m.opt.cone == mj.mjtCone.mjCONE_PYRAMIDAL
        self.offsets = np.arange(4)
        self.metadata = dict(case=json.dumps(asdict(env.case)), joints=JOINTS, dt=env.dt,
                             position_limits=POSITION_LIMITS, torque_limits=TORQUE_LIMITS,
                             motor_gain=env.effects.gain, torque_scale=env.effects.capacity,
                             motor_peak=env.motor_peak, physics_dt=m.opt.timestep,
                             damping=m.dof_damping[6:].copy(), frictionloss=m.dof_frictionloss[6:].copy(),
                             floor_normal=self.normal, floor_origin=m.geom_pos[self.floor].copy())

    def _record_detail(self, env):
        i, a, m, d = self.size, self.rows, env.model, env.data
        if i == 0:
            for name, sample in zip(("imu_quat", "imu_gyro", "imu_accel", "q_meas", "dq_meas"),
                                    env.reset_sample):
                self.metadata["reset_"+name] = sample
        a["time"][i] = i*env.dt
        a["imu_tick"][i] = env.imu_tick
        a["obs_tick"][i] = env.obs_tick
        a["action_tick"][i] = env.action_tick
        a["delay_ticks"][i] = env.delay_obs, env.delay_action
        a["mu"][i] = env.mu
        a["dq"][i], a["ddq"][i] = env.dq, d.qacc[6:]
        a["q_meas"][i], a["dq_meas"][i] = env.measured_q, env.measured_dq
        a["q_ref"][i], a["q_sent"][i] = env.q_ref, env.sent
        a["kp"][i], a["kd"][i] = env.kp, env.kd
        a["tau_ff"][i], a["motor_dq"][i] = env.tau_ff, env.motor_dq
        a["motor_kp"][i], a["motor_kd"][i] = env.motor_kp, env.motor_kd
        a["dq_after_ms"][i] = d.qvel[6:]
        a["imu_source_ms"][i], a["imu_shock"][i] = env.imu_source_ms, env.imu_shock
        a["parallel_next"][i] = env.parallel_next
        a["tau_raw"][i], a["tau"][i] = env.tau_raw, d.qfrc_actuator[6:]
        a["parallel_nm"][i] = env.parallel_nm
        a["power"][i] = a["tau"][i]*env.dq
        sample = env.history[-1]
        a["imu_quat"][i], a["imu_gyro"][i], a["imu_accel"][i] = sample[:3]

    def record(self, env, cmd):
        i, a, m, d = self.size, self.rows, env.model, env.data
        if self.detail:
            self._record_detail(env)
        a["q"][i], a["cmd"][i] = env.q, cmd
        a["push"][i] = d.xfrc_applied[env.pelvis, :3]
        a["torso_xyz"][i] = d.xpos[self.torso]
        a["torso_R"][i] = d.xmat[self.torso].reshape(3, 3)
        foot_R = d.xmat[self.feet].reshape(2, 3, 3)
        a["foot_axis"][i] = foot_R[:, :, 0]
        a["sole_xyz"][i] = d.xpos[self.feet] + foot_R @ [.03, 0., -.04]
        a["knee_xyz"][i] = d.xpos[self.knees]
        contacts = d.contact.geom
        collision = self.collision[contacts[:, 0], contacts[:, 1]].any()
        a["leg_collision"][i] = collision
        # External forces on each terminal foot equal floor reactions in the
        # absence of self contact. Resolve individual contacts if this is false.
        if collision or (self.detail and not self.pyramid):
            self._contacts(m, d, i)
        else:
            mj.mj_rnePostConstraint(m, d)
            a["foot_force"][i] = d.cfrc_ext[self.feet, 3:]
            if self.detail:
                # Three-dimensional pyramidal contacts have four ray weights.
                # Their sum is the normal force returned by mj_contactForce.
                side = self.foot_side[contacts[:, 1]]
                valid = (contacts[:, 0] == self.floor) & (side >= 0) & (d.contact.efc_address >= 0)
                side = side[valid]
                address = d.contact.efc_address[valid]
                normal = d.efc_force[address[:, None] + self.offsets].sum(axis=1)
                offset = d.contact.pos[valid]-a["sole_xyz"][i, side]
                front = np.einsum("ij,ij->i", offset, a["foot_axis"][i, side]) > 0.
                a["sole_load"][i] = np.bincount(2*side+front, weights=normal, minlength=4).reshape(2, 2)
        self.size += 1

    def _contacts(self, m, d, i):
        a = self.rows
        forces = a["foot_force"][i]
        loads = a["sole_load"][i] if self.detail else np.empty((2, 2))
        forces.fill(0.)
        loads.fill(0.)
        wrench = np.empty(6)
        for index, c in enumerate(d.contact):
            if self.floor not in c.geom:
                continue
            body = m.geom_bodyid[int(c.geom[0]+c.geom[1])-self.floor]
            if body not in self.feet:
                continue
            side = self.feet.index(body)
            mj.mj_contactForce(m, d, index, wrench)
            sign = 1 if c.geom[0] == self.floor else -1
            forces[side] += sign*(c.frame.reshape(3, 3).T @ wrench[:3])
            front = int((c.pos-a["sole_xyz"][i, side]) @ a["foot_axis"][i, side] > 0)
            loads[side, front] += wrench[0]

    def fallen(self):
        i = self.size - 1
        r = self.rows["torso_R"][i, 2, 2]
        h = (self.rows["torso_xyz"][i] - self.metadata["floor_origin"]) @ self.normal
        return not (r >= np.cos(np.deg2rad(30)) and h >= .78)

    def arrays(self):
        return {k: v[:self.size] for k, v in self.rows.items()}

    def save(self, path):
        if not self.detail:
            raise ValueError("scoring-only records are not complete traces")
        with Path(path).open("xb") as f:
            np.savez(f, **self.arrays(), **self.metadata)
