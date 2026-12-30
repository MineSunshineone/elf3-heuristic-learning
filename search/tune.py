"""Train-only diagonal CEM. No external weights or policy code generation."""
import argparse
import ast
from search.window import Screening
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from eval.benchmark import POLICY, ROOT, course, fingerprint, seeds, write_json
from policy.heuristic_walk import Gains
import numpy as np

# Initial local sigma, lower and upper bounds. No simultaneous whole-policy search.
from eval.gate_a import require_pass

GROUPS = {
    "omni": dict(stride_gain=(.006,.13,.18), level=(.1,0.,1.5),
                 period=(.008,.25,.34), capture_x=(.05,.1,.9),
                 capture_y=(.045,.12,.8), turning=(.02,.1,.37)),
    "support": dict(pressure=(.1,.8,2.2), damping=(.025,.2,.6),
                    bank=(.05,.3,1.2), bank_rate=(.02,.12,.32),
                    contact_filter=(.004,.01,.05), sensed_load=(.046,.1,.72))
}
FOCUS = {"omni": ("omni","start_stop"),
         "support": ("push_stand_60","push_stand_80","push_stand_100")}


def require_gate():
    try:
        require_pass(ROOT/"exports/gate_a.json")
    except PermissionError as ex:
        raise RuntimeError(str(ex)) from ex


def train_screen(group, incumbent, rng):
    if incumbent["split"] != "train":
        raise ValueError("only Train may enter the inner loop")
    scenes = list(course(seeds()["train"]))
    if [x.seed for x in scenes] != [x["seed"] for x in incumbent["cases"]]:
        raise ValueError("incumbent and Train differ")
    failures = [s for s, row in zip(scenes, incumbent["cases"]) if not row["passed"]]
    rng.shuffle(failures)
    # Round-robin by type so long omni cases cannot displace all push failures.
    bins = [[s for s in failures if s.name == name] for name in FOCUS[group]]
    selected = []
    while any(bins) and len(selected) < 8:
        for pending in bins:
            if pending and len(selected) < 8:
                selected.append(pending.pop(0))
    if len(selected)<6:
        rest = [s for s in failures if s not in selected and s.name!="stand"]
        selected.extend(rest[:8-len(selected)])
    if len(selected)<6:
        raise ValueError("insufficient failures for screening, use trajectory review")
    stand = [s for s in scenes if s.name == "stand"]
    return selected + [stand[j] for j in rng.choice(len(stand), 4, replace=False)]


def render_defaults(original, params):
    """Edit only the numeric RHS of a declared Gains field, never executable text."""
    node = next(n for n in ast.parse(original).body if isinstance(n, ast.ClassDef) and n.name == "Gains")
    fields = {n.target.id: n.value for n in node.body if isinstance(n, ast.AnnAssign)}
    lines = original.splitlines(keepends=True)
    for key, value in params.items():
        if not np.isfinite(value):
            raise ValueError(key)
        span = fields[key]
        if type(ast.literal_eval(span)) is not float:
            raise ValueError(key)
        line = lines[span.lineno-1]
        lines[span.lineno-1] = line[:span.col_offset]+repr(float(value))+line[span.end_col_offset:]
    return "".join(lines)


def write_policy(text):
    temporary = POLICY.with_suffix(".pending")
    with temporary.open("x") as f:
        f.write(text)
    os.replace(temporary, POLICY)


def full_check(original, params, jobs, output):
    """A candidate is temporary until an independent full Train process accepts it."""
    candidate = render_defaults(original, params)
    if POLICY.read_text() != original:
        raise RuntimeError("policy changed during tuning")
    proof = ROOT/"exports/gate_a.json"
    previous = proof.read_bytes()
    write_policy(candidate)
    accepted = False
    try:
        check = subprocess.run([sys.executable, "-B", "-m", "eval.gate_a"], cwd=ROOT,
                               capture_output=True, text=True)
        if check.returncode:
            output.write_text(check.stdout+check.stderr)
            if check.returncode==1 and "Traceback" not in check.stderr:
                return None
            raise RuntimeError(check.stderr)
        require_gate()
        command = [sys.executable, "-B", "-m", "eval.benchmark", "train",
                   "--jobs", str(jobs), "--traces", "none"]
        run = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
        output.write_text(run.stdout + run.stderr)
        if run.returncode not in (0, 1) or not run.stdout.strip():
            raise RuntimeError(run.stderr)
        report = json.loads((Path(run.stdout.splitlines()[0])/"scorecard.json").read_text())
        if report["policy_sha256"] != sha256(candidate.encode()).hexdigest():
            raise RuntimeError("unexpected candidate hash")
        accepted = run.returncode == 0 and report["gate"] == "PASS"
        return report
    finally:
        if not accepted and POLICY.read_text() == candidate:
            write_policy(original)
            proof.write_bytes(previous)


def tune(group, seconds, jobs, seed):
    require_gate()
    if (ROOT/"exports/phase1_frozen.json").exists():
        raise RuntimeError("phase 1 is closed")
    incumbent = json.loads((ROOT/"exports/train_500Hz/scorecard.json").read_text())
    identity = fingerprint("train", 500)
    if identity["suite_sha256"] != incumbent["suite_sha256"]:
        raise ValueError("exam fingerprint changed")
    rng = np.random.default_rng(seed)
    screen = train_screen(group, incumbent, rng)
    domain = GROUPS[group]
    keys = list(domain)
    if not 6 <= len(keys) <= 12:
        raise ValueError("expected 6 to 12 active gains")
    sigma, lower, upper = np.asarray(list(domain.values())).T
    defaults = asdict(Gains())
    center = np.array([defaults[k] for k in keys])
    original = POLICY.read_text()
    folder = ROOT/"logs"/datetime.now(timezone.utc).strftime("tune_%Y%m%dT%H%M%S.%fZ")
    folder.mkdir()
    history = []
    record = dict(group=group, keys=keys, seed=seed, jobs=jobs, policy=identity["policy_sha256"],
                  suite=identity["suite_sha256"], train_seeds=[s.seed for s in screen],
                  trials=history, finalists=[])
    print(folder, group, keys, flush=True)
    begin = perf_counter()
    with Screening(screen,incumbent) as pool:
        record["start_s"] = pool.starts
        while True:
            generation = []
            for j in range(6):
                if len(history) >= 2 and perf_counter()-begin > seconds:
                    break
                x = center if not history else np.clip(rng.normal(center, sigma), lower, upper)
                params = {k: round(float(v), 7) for k, v in zip(keys, x)}
                t = perf_counter()
                results = pool.probe(params)
                metrics, passed = zip(*results)
                value = float(np.mean(metrics[:-4])) - .5*(4-sum(passed[-4:]))
                row = dict(params=params, objective=value, passes=sum(passed[:-4]),
                           stand=sum(passed[-4:]), seconds=round(perf_counter()-t, 3))
                history.append(row)
                generation.append(row)
                print(len(history), round(value, 4), row["passes"], row["stand"], row["seconds"], flush=True)
                write_json(folder/"search.json", record)
            if len(generation) < 6 or perf_counter()-begin > seconds:
                break
            elite = sorted(generation, key=lambda r: r["objective"], reverse=True)[:2]
            samples = np.array([[r["params"][k] for k in keys] for r in elite])
            center = .25*center + .75*samples.mean(axis=0)
            sigma = .52*sigma + .38*samples.std(axis=0)
    # Full scoring includes every case and the real gate. Do not promote a quick score.
    if fingerprint("train", 500) != identity:
        raise RuntimeError("inputs changed during search")
    best = incumbent["summary"]["total"]["passed"]
    for i, row in enumerate(sorted(history[1:], key=lambda r: r["objective"], reverse=True)[:2]):
        if row["stand"] < 4:
            continue
        report = full_check(original, row["params"], jobs, folder/f"finalist_{i+1}.log")
        if report is None:
            record["finalists"].append(dict(gate="GATE_A_REJECT",params=row["params"]))
            write_json(folder/"search.json",record)
            continue
        result = report["summary"]
        total = result["total"]["passed"]
        record["finalists"].append(dict(run=report["run"], gate=report["gate"], total=total,
                                        params=row["params"]))
        write_json(folder/"search.json", record)
        print(report["run"], report["gate"], total, report["regressed_buckets"], flush=True)
        with (ROOT/"logs/experiments.md").open("a") as log:
            scores = "、".join(f"{k} {v['passed']}/{v['total']}" for k,v in result.items())
            top = list(report["failures"].items())[:3]
            log.write(f"\n- [{group} · {len(keys)} 项 · {len(history)} 次快筛]({folder.name}/search.json) "
                      f"[{report['run']}]({report['run']}/scorecard.md) {best}→{total}，"
                      f"{report['gate']}。{scores}。主要失败 {top}。\n")
        if report["gate"] == "PASS":
            original = POLICY.read_text()
            if total > best or result["total"]["completed"] > incumbent["summary"]["total"]["completed"]:
                break
            best = total
    record["elapsed_s"] = round(perf_counter()-begin, 2)
    write_json(folder/"search.json", record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=GROUPS)
    parser.add_argument("--seconds", type=int, default=80, help="screening budget, excluding full checks")
    parser.add_argument("--jobs", type=int, default=12, choices=range(1, 15))
    parser.add_argument("--seed", type=int, default=20261230, help="CEM stream only, never scenario seeds")
    args = parser.parse_args()
    if args.seconds <= 0:
        parser.error("search time must be positive")
    tune(args.group, args.seconds, args.jobs, args.seed)


if __name__ == "__main__":
    main()
