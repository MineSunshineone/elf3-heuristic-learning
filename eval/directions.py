"""Short flat-ground directional checks, separate from the scored cohorts."""
import argparse
from concurrent.futures import ProcessPoolExecutor

from eval.benchmark import REST, Scenario, score, template, fingerprint, write_json, ROOT
from eval.telemetry import Telemetry
from sim.env import Environment
from sim.perturbations import Conditions
import numpy as np


def probe(job):
    goal, hz, imu, duration = job
    case = Conditions(imu_hz=imu)
    stop = .8+duration
    scene = Scenario("flat", 0, imu, ((.8,REST), (stop,goal), (stop+3.,REST)))
    env = Environment(case, hz=hz)
    log = Telemetry(env, round((stop+3.)*hz), detail=False)
    for end, cmd in scene.segments:
        while env.tick < round(end*hz):
            env.step(cmd, log)
            if log.fallen():
                break
        if log.fallen():
            break
    result = score(scene, log, log.fallen())
    result["goal"] = goal
    result["hold_s"] = duration
    result["travel_m"] = log.rows["torso_xyz"][log.size-1,:2].tolist()
    result["peak_motor_rate"] = float(env.motor_peak.max())
    if result["peak_motor_rate"] > 40:
        result["reasons"].append("motor_overspeed")
        result["passed"] = False
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hz", choices=[500,1000], type=int, default=500)
    parser.add_argument("--imu", choices=[200,500], type=int, default=500)
    args = parser.parse_args()
    goals = [(v,0.,0.) for v in (-.5,.2,.35,.4,.6,.8)]
    goals += [(0.,v,0.) for v in (-.4,.4)] + [(0.,0.,v) for v in (-1.,1.)]
    identity = fingerprint("flat", args.hz)
    template()
    with ProcessPoolExecutor(max_workers=10) as pool:
        jobs = [(goal,args.hz,args.imu,4.) for goal in goals]
        jobs += [((speed,0.,0.),args.hz,args.imu,12.) for speed in (.2,.35,.4)]
        cases = list(pool.map(probe, jobs))
    if identity != fingerprint("flat", args.hz):
        raise RuntimeError("policy changed during measurement")
    for row in cases:
        avg = np.round(row["windows"][0]["measured"], 2) if row["windows"] else "incomplete"
        print(row["goal"], row["hold_s"], round(row["elapsed_s"],2), avg, row["reasons"])
    name = f"directions_{identity['policy_sha256'][:10]}_{args.hz}_{args.imu}.json"
    write_json(ROOT/"logs"/name, dict(**identity, imu=args.imu, cases=cases))


if __name__ == "__main__":
    main()
