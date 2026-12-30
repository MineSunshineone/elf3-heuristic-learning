"""WSLg display of a live diagnostic, with a fresh controller for each revision."""
from hashlib import sha256
import json
from multiprocessing import get_context
from queue import SimpleQueue
from time import monotonic, sleep

import mujoco as mj
import numpy as np
from eval.benchmark import ROOT, POLICY, course, seeds, score, run_one
from eval.gate_a import require_pass, scenario
from eval.telemetry import Telemetry
from sim.env import Environment
from sim.perturbations import Conditions, randomized
from viewer.play_keyboard import Display


def source():
    return sha256(POLICY.read_bytes()).hexdigest()


def worker(pipe,tag):
    if tag!=source():
        return
    try:
        require_pass(ROOT/"exports/gate_a.json")
    except PermissionError:
        mode = "Gate A"
        cases = [(i,scenario(i)) for i in (3,4,11,2,10,1,5,6,7,8,9,0)]
    else:
        mode = "Train"
        group = list(course(seeds()["train"]))
        focus = [3,4,30,32,42,44,6,7,11,25,27,37,33,8]
        cases = [(i,group[i]) for i in focus+sorted(set(range(48))-set(focus))]
    try:
        for j,trial in cases:
            if tag!=source():
                return
            c = randomized(trial.seed,imu_hz=trial.imu) if mode=="Train" else Conditions(
                seed=trial.seed,noise_scale=1.,drivetrain_noise=True,joint_jitter=.003)
            e = Environment(c)
            count = round(trial.segments[-1][0]*e.hz)
            log = Telemetry(e,count,detail=False)
            pipe.send(("case",mode,j,trial,c))
            start = monotonic()
            for i in range(count):
                if trial.force and i==round(trial.onset*e.hz):
                    e.push(trial.degrees,trial.force,trial.width)
                cmd = next(cmd for end,cmd in trial.segments if i<round(end*e.hz))
                e.step(cmd,log)
                done = log.fallen() or i+1==count
                if not done and i%25:
                    continue
                p = e.policy
                normal = getattr(p,"ground",None)
                grade = None if normal is None else np.degrees(np.arcsin(
                    np.clip([-normal[2][0],-normal[2][1]],-1.,1.)))
                forces = log.rows["foot_force"][i]@log.normal
                pipe.send(("sample",e.data.time,e.data.qpos.copy(),cmd,log.rows["push"][i],forces,
                           grade,p.weights,getattr(p,"recovery",0.),done,log.fallen()))
                if done:
                    sleep(.65)
                    break
                sleep(max(0.,start+e.data.time-monotonic()))
    finally:
        pipe.close()


def main():
    ctx = get_context("spawn")
    view = Display(Environment())
    try:
        while view.window.is_running():
            tag = source()
            rx,tx = ctx.Pipe(False)
            proc = ctx.Process(target=worker,args=(tx,tag),daemon=True)
            proc.start()
            tx.close()
            try:
                while view.window.is_running():
                    if not rx.poll(.1):
                        if not proc.is_alive():
                            break
                        continue
                    try:
                        packet = rx.recv()
                    except EOFError:
                        break
                    if packet[0]=="case":
                        _,mode,index,trial,c = packet
                        env = Environment(c)
                        continue
                    _,t,q,cmd,force,loads,grade,weights,recovery,done,fall = packet
                    d = env.data
                    d.qpos[:] = q
                    d.time = t
                    d.xfrc_applied[env.pelvis,:3] = force
                    mj.mj_forward(env.model,d)
                    status = "FALL" if fall else "END" if done else "RECOVERY" if recovery else "LIVE"
                    labels = ("ELF3  |  LIVE DIAGNOSTIC\nSource\nTime\nCmd x / y / yaw\n"
                              "Ground pitch / roll\nEstimate\nFriction L / R\nLoad L / R\nEstimated share\nPush\nState")
                    estimate = "waiting" if grade is None else f"{grade[0]:+.1f} / {grade[1]:+.1f} deg"
                    values = (f"{tag[:8]}  /  500 Hz\n{mode}  #{index+1}  {trial.name}\n"
                              f"{t:.2f} / {trial.segments[-1][0]:.1f} s\n"
                              + " ".join(f"{x:+.2f}" for x in cmd)+"\n"
                              f"{c.pitch_deg:+.1f} / {c.roll_deg:+.1f} deg\n{estimate}\n"
                              f"{c.mu_left:.2f} / {c.mu_right:.2f}\n{loads[0]:.0f} / {loads[1]:.0f} N\n"
                              f"{weights[0]:.0%} / {weights[1]:.0%}\n{np.linalg.norm(force):.0f} N ({trial.force} N planned)\n{status}")
                    view.draw(env,overlay=(labels,values))
            finally:
                rx.close()
                if proc.is_alive():
                    proc.terminate()
                proc.join()
    finally:
        view.window.close()


if __name__=="__main__":
    main()
