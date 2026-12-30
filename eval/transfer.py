"""Simulated handover from a stationary position command. No hardware I/O."""
import json
from pathlib import Path
import numpy as np
from eval.gate_a import Monitor
from policy.heuristic_walk import JOINTS
from policy.handoff import BrakeTransfer
from sim.env import PAIRS, PAIR_MAX


def read_brake():
    data = json.loads((Path(__file__).resolve().parents[1]/"sim/assets/stand.json").read_text())
    if tuple(data["joints"])!=JOINTS:
        raise ValueError("invalid standing profile joint order")
    return tuple(tuple(data[k]) for k in ("q","kp","kd"))


class TransferProbe(Monitor):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.difference = 0.
        self.previous = None
        self.samples = []

    def _motor_loop(self):
        super()._motor_loop()
        tau = self.data.ctrl.copy()
        tau[PAIRS] = self.parallel_nm
        if self.previous is not None:
            self.difference = max(self.difference,float(np.max(abs(tau-self.previous))))
        self.previous = tau
        self.samples.append((self.q[PAIRS],self.dq[PAIRS],self.data.ctrl[PAIRS]))


def transfer(frame,case,hz=500):
    e = TransferProbe(case,BrakeTransfer(frame),hz=hz,initial_pd=frame)
    zero = None
    target_jump = 0.
    tilt = []
    for i in range(2*hz):
        previous = e.q_ref.copy()
        e.step()
        if i==0:
            zero = max(float(np.max(abs(e.sent-frame[0]))),float(np.max(np.abs(e.policy.tau_ff))))
        target_jump = max(target_jump,float(max(abs(e.q_ref-previous))))
        tilt.append(float(np.degrees(np.arccos(np.clip(e.tilt,-1.,1.)))))
        if i+1==hz//2:
            window = dict(first_target_or_ff_jump=zero,peak_target_delta_rad=target_jump,
                          peak_torque_delta_nm_per_ms=e.difference, peak_tilt_deg=tilt[-1],
                          peak_motor_rad_s=float(max(e.motor_peak)),parallel_peak_nm=e.pair_peak_nm.tolist(),
                          parallel_fraction=float(max(e.pair_peak_nm/PAIR_MAX)),
                          peak_torque_nm=e.joint_peak[0].tolist(),self_contact=e.collision)
        if e.tilt < .8660254:
            break
    return dict(hz=hz, seed=case.seed,imu=case.imu_hz,elapsed_s=e.tick/hz,
                first_half=window if e.tick>=hz//2 else None, peak_tilt_deg=tilt[-1],
                fallen=bool(e.tilt<.8660254), self_contact=e.collision),np.array(e.samples[:500])
