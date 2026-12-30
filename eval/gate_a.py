"""Flat-ground prerequisite. No randomized course IDs or privileged policy inputs."""
import argparse
from datetime import datetime, timezone
import os

os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, fields
from hashlib import sha256
from time import perf_counter
from pathlib import Path

from eval.benchmark import (ROOT, REST, Scenario, score, steady_ranges, kinematics,
                            fingerprint, template, write_json)
from eval.telemetry import Telemetry
from sim.env import Environment, PAIR_MAX
from sim.perturbations import Conditions
from policy.heuristic_walk import Gains, HeuristicWalk, JOINTS, TORQUE_LIMITS
import numpy as np

SUITE = "6f079d862b7368727db9868dc3a6c1edcc3fbf787e1100cbd30aa78848ee5980"
CASES = (
    ("stand", REST), ("forward_02", (.2,0.,0.)), ("forward_04", (.4,0.,0.)),
    ("forward_08", (.8,0.,0.)), ("forward_06", (.6,0.,0.)), ("reverse", (-.5,0.,0.)),
    ("left", (0.,.4,0.)), ("right", (0.,-.4,0.)), ("ccw", (0.,0.,1.)), ("cw", (0.,0.,-1.)),
    ("start_stop", (.8,0.,0.)), ("arc", (.6,0.,.5)))


def identity(hz=500):
    ident = fingerprint("gate_a", hz)
    if ident["suite_sha256"] != SUITE or len(fields(Gains)) > 45:
        raise ValueError("changed frozen exam or parameter limit")
    for file in (ROOT/"policy/kinematics.py",Path(__file__)):
        ident[file.name] = sha256(file.read_bytes()).hexdigest()
    return ident


def require_pass(path):
    import json
    if not path.is_file():
        raise PermissionError("complete Gate A first")
    record = json.loads(path.read_text())
    rows = record.get("cases",[])
    if (any(record.get(k)!=v for k,v in identity().items()) or record.get("passed")!=len(CASES)
            or len(rows)!=len(CASES) or any(
                r["seed"]!=scenario(i).seed or r["name"]!=CASES[i][0] or not r["passed"]
                or r["reasons"] or not r["complete"] or r["elapsed_s"]<scenario(i).segments[-1][0]
                for i,r in enumerate(rows))):
        raise PermissionError("the current controller lacks a matching passing Gate A report")


def scenario(index):
    name, cmd = CASES[index]
    if name == "stand":
        segments = ((8.,REST),)
    elif name in ("start_stop","arc"):
        segments = ((1.,REST),(5.6,cmd),(8.8,REST))
    else:
        segments = ((.6,REST),(5.,cmd),(8.,REST))
    return Scenario(name, 903001+index, 500, segments)


class Monitor(Environment):
    """Observe both 1 kHz motor ticks even when telemetry runs at 500 Hz."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.peak = np.zeros(31)
        self.pair_peak = np.zeros(6)
        self.hip_error = 0.
        self.collision = False
        self.min_knee = float("inf")
        self.min_width = float("inf")
        self.pads = np.array([[self.model.geom(f"{side}_foot{i}_collision").id for i in range(1,8)]
                              for side in "lr"])
        self.radius, self.half_length = self.model.geom_size[self.pads,:2].transpose(2,0,1)
        self.gap = self.max_gap = np.zeros(2)
        self.tilt = 1.
        self.mask = Telemetry(self,1,detail=False).collision
        self.knees = [self.model.body(s+"_knee_y_link").id for s in "lr"]
        self.steady = False
        self.steady_peak = np.zeros(4)

    def _motor_loop(self):
        super()._motor_loop()
        d = self.data
        self.hip_error = max(self.hip_error, abs(self.q_ref[4]-self.q[4]),abs(self.q_ref[10]-self.q[10]))
        np.maximum(self.peak,abs(d.ctrl),out=self.peak)
        np.maximum(self.pair_peak,abs(self.parallel_nm),out=self.pair_peak)
        # Only this flat exam uses world z. Lowest point of all seven capsules.
        base = d.geom_xpos[self.pads,2] - d.geom_xpos[self.floor,2]
        self.gap = (base - self.radius - self.half_length*abs(d.geom_xmat[self.pads,8])).min(axis=1)
        self.max_gap = np.maximum(self.max_gap,self.gap)
        if self.steady:
            np.maximum(self.steady_peak,abs(self.parallel_nm[:4]),out=self.steady_peak)
        R = d.xmat[1]
        self.tilt = min(self.tilt,R[8])
        c = d.contact.geom
        if not self.collision:
            self.collision = bool(self.mask[c[:,0],c[:,1]].any())
        left,right = self.knees
        x,y = d.xpos[left,:2]-d.xpos[right,:2]
        norm = max(1.e-8, (R[0]**2+R[3]**2)**.5)
        self.min_knee = min(self.min_knee,(R[0]*y-R[3]*x)/norm)
        left,right = self.soles
        x,y = d.xpos[left,:2]-d.xpos[right,:2]
        diff = d.xmat[left]-d.xmat[right]
        x += .03*diff[0]-.04*diff[2]
        y += .03*diff[3]-.04*diff[5]
        self.min_width = min(self.min_width,(R[0]*y-R[3]*x)/norm)


def measure(job, display=None):
    index,hz,params,folder = job
    trial = scenario(index)
    # Only flat terrain is fixed. All sensors, delay, losses and the 1 ms
    # parallel-command queue remain active, including impact disturbances.
    case = Conditions(seed=trial.seed, noise_scale=1., drivetrain_noise=True, joint_jitter=.003)
    env = Monitor(case,HeuristicWalk(**params),hz=hz)
    log = Telemetry(env,round(trial.segments[-1][0]*hz),detail=folder is not None)
    start = 0.
    for until, goal in trial.segments:
        settled = start+max(abs(goal[0])/.65,abs(goal[1])/.45,abs(goal[2])/1.2)
        while env.tick < round(until*hz):
            env.steady = goal != REST and env.tick >= round(settled*hz)
            env.step(goal,log)
            if display is not None and not display(trial,env,log,goal,None):
                return
            if log.fallen() or env.tilt < .866025404:
                break
        if env.tick < round(until*hz) or log.fallen() or env.tilt < .866025404:
            break
        start = until
    r = score(trial,log,log.fallen() or env.tilt < .866025404)
    a = log.arrays()
    _,toe,width,_,_ = kinematics(a,env.dt)
    support = a["foot_force"]@log.normal > 20.
    # The original exam remains in force. Gate A additionally enforces the
    # user's stricter instantaneous flat-ground criteria in settled intervals.
    masks = list(steady_ranges(trial,a["time"],a["cmd"]))
    straight = np.logical_or.reduce(masks) if masks else np.zeros(len(width),bool)
    ang = toe[straight[:,None] & support]
    # Gate A covers lateral and turning widths as well. Keep the original
    # frozen straight mask for toe yaw and for the underlying course.
    settled = straight.copy()
    previous, start = REST, 0.
    for until, goal in trial.segments:
        ramp = max(abs(x-y)/rate for x,y,rate in zip(previous,goal,(.65,.45,1.2)))
        settled |= (a["time"]>=start+ramp) & (a["time"]<until)
        previous, start = goal,until
    minwidth = float(width[settled].min()) if settled.any() else None
    R = a["torso_R"]
    roll = np.arctan2(R[:,2,1],R[:,2,2])
    pitch = np.arcsin(np.clip(-R[:,2,0],-1.,1.))
    hip = float(np.degrees(env.hip_error))
    fraction = float(env.steady_peak.max()/PAIR_MAX[0])
    moving = np.any(a["cmd"]!=0.,axis=1)
    coord = posture_window = None
    selected = moving & settled
    if selected.any():
        forward = R[selected,:2,0]
        forward = forward/np.maximum(1e-8,np.linalg.norm(forward,axis=1,keepdims=True))
        centre = a["sole_xyz"][selected,:,:2].mean(axis=1)
        ahead = np.sum((centre-a["torso_xyz"][selected,:2])*forward,axis=1)
        posture_window = dict(seconds=float(selected.sum()*env.dt),
                              mean_pitch_deg=float(np.degrees(pitch[selected].mean())),
                              mean_feet_ahead_m=float(ahead.mean()),
                              min_width_m=float(width[selected].min()))
    if moving.any():
        q = a["q"][moving]
        arms = q[:,(15,22)]
        corr = np.corrcoef(arms.T)[0,1] if len(q)>2 and min(arms.std(axis=0))>1e-8 else 0.
        stance = q[:,(6,12)][support[moving]]
        coord = dict(shoulder_corr=float(corr), waist_std_deg=float(np.degrees(q[:,2].std())),
                     support_knee_deg=float(np.degrees(np.median(stance))) if len(stance) else None)
        if not len(stance) or coord["support_knee_deg"]>45:
            r["reasons"].append("support_knee")
    hard = dict(hip_x=hip>=8., ankle_motor=fraction>=.85, leg_contact=env.collision,
                knee_width=env.min_knee<.12, foot_width=env.min_width<.10,
                motor_overspeed=env.motor_peak.max()>40.,
                steady_20cm=minwidth is not None and minwidth<.20,
                toe_0_10=len(ang) and (ang.min()<0. or ang.max()>10.))
    r["reasons"] = sorted(set(r["reasons"]) | {k for k,v in hard.items() if v})
    r.update(passed=not r["reasons"], target=CASES[index][1], peak_hip_error_deg=hip,
             ankle_fraction=fraction if selected.any() else None, cruise=posture_window,
             peak_motor_fraction=(env.pair_peak/PAIR_MAX).tolist(),
             peak_joint_fraction=dict(zip(JOINTS,(env.peak/TORQUE_LIMITS).tolist())),
             motor_peak_rad_s=float(env.motor_peak.max()), coordination=coord,
             steady_min_width=minwidth, min_knee_m=float(env.min_knee),
             peak_sole_clearance_mm=(1000*env.max_gap).tolist(),
             single_support_s=(env.dt*np.count_nonzero(support & ~support[:,::-1],axis=0)).tolist(),
             max_roll_deg=float(np.degrees(abs(roll).max())), max_pitch_deg=float(np.degrees(abs(pitch).max())),
             toe_steady_deg=[float(ang.min()),float(ang.max())] if len(ang) else None,
             schedule=trial.segments, conditions=asdict(case))
    if folder is not None:
        log.save(folder/(trial.name+".npz"))
    if display is not None:
        display(trial,env,log,goal,r)
    return r


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hz",type=int,choices=(500,1000),default=500)
    parser.add_argument("--jobs",type=int,default=12,choices=range(1,15))
    parser.add_argument("--traces",action="store_true")
    args = parser.parse_args()
    stamp = identity(args.hz)
    label = "gate_a_"+stamp["policy_sha256"][:12]+"_"+str(args.hz)+"_"+datetime.now(
        timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = ROOT/"logs"/label
    out.mkdir(parents=True)
    for path in [ROOT/"policy/heuristic_walk.py",ROOT/"policy/kinematics.py",Path(__file__)]:
        (out/path.name).write_bytes(path.read_bytes())
    start = perf_counter()
    template()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        rows = list(pool.map(measure,[(i,args.hz,{},out if args.traces else None) for i in range(12)]))
    if identity(args.hz) != stamp:
        raise ValueError("inputs changed during Gate A")
    seconds = perf_counter()-start
    passed = sum(r["passed"] for r in rows)
    report = dict(**stamp,cases=rows,passed=passed,seconds=seconds)
    write_json(out/"gate.json",report)
    for r in rows:
        v = r["windows"][0]["measured"] if r["windows"] else []
        motor = '-' if r['ankle_fraction'] is None else f"{r['ankle_fraction']:.0%}"
        print(f'{r["name"]:12s} {r["elapsed_s"]:5.2f}s {r["max_roll_deg"]:4.1f}/{r["max_pitch_deg"]:4.1f}'
              f' hip {r["peak_hip_error_deg"]:4.1f} motor {motor}',
              np.round(v,2),",".join(r["reasons"]) or "PASS")
    print(out, f"{passed}/12 in {seconds:.2f} s")
    if args.hz==500 and passed==12:
        write_json(ROOT/"exports/gate_a.json",report)
    return int(passed!=12)


if __name__ == "__main__":
    raise SystemExit(main())
