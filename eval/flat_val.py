"""Paired flat Train with the development seeds, or fresh single-use flat validation."""
import argparse
from dataclasses import asdict, replace
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import secrets

from eval.benchmark import (ROOT, course, seeds, fingerprint, score, summarize, template, write_json)
from eval.gate_a import require_pass
from eval.telemetry import Telemetry
from sim.env import Environment
from sim.perturbations import randomized

OUT = ROOT/"logs/flat_val"


def evaluate(scene):
    case = replace(randomized(scene.seed,imu_hz=scene.imu),roll_deg=0.,pitch_deg=0.)
    e = Environment(case)
    trace = Telemetry(e,round(scene.segments[-1][0]*e.hz),detail=SAVE)
    for end,cmd in scene.segments:
        while e.tick<round(end*e.hz):
            if scene.force and e.tick==round(scene.onset*e.hz):
                e.push(scene.degrees,scene.force,scene.width)
            e.step(cmd,trace)
            if trace.fallen():
                break
        if trace.fallen():
            break
    r=score(scene,trace,trace.fallen())
    path=Path("traces")/f"{scene.name}_{scene.seed}.npz"
    if SAVE:
        trace.save(OUT/path)
    else:
        path = ""
    r.update(trace=str(path),schedule=scene.segments,conditions=asdict(case),
             motor_peak_rad_s=float(e.motor_peak.max()), joint_peaks=e.joint_peak.tolist(),
             motor_rates=e.motor_peak.tolist(),parallel_nm=e.pair_peak_nm.tolist())
    if r["motor_peak_rad_s"]>40.:
        r["reasons"].append("motor_overspeed")
        r["passed"]=False
    return r


def main():
    require_pass(ROOT/"exports/gate_a.json")
    global OUT,SAVE
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split",choices=("flat_train","flat_val"))
    parser.add_argument("--traces",action="store_true")
    args=parser.parse_args()
    stamp=fingerprint(args.split,500)
    SAVE=args.traces
    OUT=ROOT/"logs"/(args.split+"_"+stamp["policy_sha256"][:12])
    stamp["protocol_sha256"]=sha256(Path(__file__).read_bytes()).hexdigest()
    excluded=set().union(*seeds().values(),range(903001,903013))
    for f in (ROOT/"logs").glob("flat_val*/manifest.json"):
        previous=json.loads(f.read_text())
        excluded.update(previous["seeds"])
        if args.split=="flat_val" and previous["policy_sha256"]==stamp["policy_sha256"]:
            raise PermissionError("flat validation already used for this revision")
    selected=seeds()["train"] if args.split=="flat_train" else []
    while len(selected)<48:
        s=secrets.randbits(52)+1
        if s not in excluded:
            excluded.add(s)
            selected.append(s)
    OUT.mkdir(exist_ok=False)
    (OUT/"traces").mkdir()
    for src in (Path(__file__),ROOT/"policy/kinematics.py",ROOT/"policy/heuristic_walk.py"):
        (OUT/src.name).write_bytes(src.read_bytes())
    print(OUT,flush=True)
    write_json(OUT/"manifest.json",dict(**stamp,seeds=selected,roll_deg=0.,pitch_deg=0.))
    template()
    scenes=list(course(selected))
    with ProcessPoolExecutor(max_workers=12) as pool:
        rows=list(pool.map(evaluate,sorted(scenes,key=lambda s:-s.segments[-1][0])))
    rows.sort(key=lambda r:selected.index(r['seed']))
    assert all(stamp[k]==v for k,v in fingerprint(args.split,500).items())
    failures=Counter(name for r in rows for name in r["reasons"])
    report=dict(**stamp,summary=summarize(rows),failures=dict(failures.most_common()),cases=rows)
    write_json(OUT/"scorecard.json",report)
    print(report["summary"],report["failures"])


if __name__=="__main__":
    main()
