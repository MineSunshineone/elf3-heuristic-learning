"""Short, reproducible continuations of Train failures. Never an acceptance score."""
from copy import copy,deepcopy
from multiprocessing import get_context
from dataclasses import replace

from eval.benchmark import REST,course,seeds,kinematics,template
from eval.telemetry import Telemetry
from sim.env import Environment
from sim.perturbations import randomized
import numpy as np


def advance(e,scene,log=None):
    if scene.force and e.tick==round(scene.onset*e.hz):
        e.push(scene.degrees,scene.force,scene.width)
    command = next(v for t,v in scene.segments if e.tick<round(t*e.hz))
    e.step(command,log)


def clone(env):
    # MjData must be independent. The preconfigured model is never modified
    # in this process. Rebind sensor views after copying all queues and RNGs.
    e = deepcopy(env,{id(env.model):env.model,id(env.data):copy(env.data)})
    e.quat = e.data.sensor("torso_quat").data
    e.gyro = e.data.sensor("torso_ang_vel").data
    e.accel = e.data.sensor("torso_lin_acc").data
    return e


def evaluate(base,scene,params):
    e = clone(base)
    for k,v in params.items():
        setattr(e.policy,k,v)
    ticks = min(round(1.1*e.hz),round(scene.segments[-1][0]*e.hz)-e.tick)
    log = Telemetry(e,ticks,detail=False)
    for _ in range(ticks):
        advance(e,scene,log)
        if log.fallen():
            break
    a = log.arrays()
    yaw,toe,w,knee,vel = kinematics(a,e.dt)
    tilt = np.arccos(np.clip(a["torso_R"][:,2,2],-1.,1.))
    tracking = np.linalg.norm(((vel-a["cmd"][:-1]).mean(axis=0))*[1.,1.,.65]) if len(vel) else 1.
    unsafe = log.fallen() or a["leg_collision"].any() or w.min()<.10 or knee.min()<.12
    reward = (log.size/ticks + np.mean(np.cos(3*tilt)) + np.exp(-3*tracking)
              +np.clip((w.min()-.10)*5,0.,.5)-2.*unsafe)
    return float(reward),bool(not unsafe)


def worker(pipe,scene,start,flat):
    try:
        c=randomized(scene.seed,imu_hz=scene.imu)
        base=Environment(replace(c,pitch_deg=0.,roll_deg=0.) if flat else c)
        for _ in range(round(start*base.hz)):
            advance(base,scene)
        pipe.send(True)
        while True:
            params = pipe.recv()
            if params is None:
                break
            pipe.send(evaluate(base,scene,params))
    finally:
        pipe.close()


class Screening:
    def __init__(self,scenes,report):
        if report['split'] not in ('train','flat_train') or not 10<=len(scenes)<=12:
            raise ValueError("6-8 failed Train cases plus 4 sampled stands required")
        allowed = {s.seed:s for s in course(seeds()['train'])}
        rows = {r['seed']:r for r in report['cases']}
        if (any(allowed.get(s.seed)!=s for s in scenes)
                or any(rows[s.seed]['passed'] for s in scenes[:-4])
                or any(s.name!='stand' for s in scenes[-4:])):
            raise ValueError("invalid screening partition")
        self.jobs=[]
        self.starts=[]
        template()
        ctx = get_context("fork")
        for s in scenes:
            r = rows[s.seed]
            if s.name=='stand':
                at=.06
            elif 'fall' in r['reasons']:
                at = max(0.,r['elapsed_s']-1.35)
            elif r.get("windows") and set(r["reasons"])&{"tracking","recovery"}:
                errors = [(max(abs(x-y)/tol for x,y,tol in zip(w["measured"],w["target"],(.08,.07,.14))),
                           w["until"]) for w in r["windows"]]
                at = max(0.,max(errors)[1]-1.1)
            elif s.force:
                at = max(0.,s.onset-.15)
            else:
                at = s.segments[-2][0]-1.1
            self.starts.append(at)
            parent,child = ctx.Pipe()
            p=ctx.Process(target=worker,args=(child,s,at,report['split']=='flat_train'),daemon=True)
            p.start()
            child.close()
            self.jobs.append((parent,p))

    def __enter__(self):
        for pipe,_ in self.jobs:
            pipe.recv()
        return self

    def probe(self,params):
        for pipe,_ in self.jobs:
            pipe.send(params)
        return [pipe.recv() for pipe,_ in self.jobs]

    def __exit__(self,*exc):
        for pipe,p in self.jobs:
            if p.is_alive():
                pipe.send(None)
            pipe.close()
            p.join()
