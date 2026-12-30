"""Reproducible ELF3 course. Only the evaluator has access to privileged telemetry."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
from math import hypot
from pathlib import Path
import os
import shutil

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import mujoco as mj
import numpy as np

from eval.telemetry import Telemetry
from policy.heuristic_walk import COMMAND_LIMITS, CONTROL_HZ, DEFAULT_HZ, JOINTS
from sim.env import Environment, XML, template
from policy.heuristic_walk import HeuristicWalk, KP_MAX, KD_MAX, TORQUE_LIMITS
from sim.perturbations import randomized

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "eval/splits.json"
SPLIT_HASH = "215d05d3dca5a05992124d559e91a75ee9b3c34a3ab4a0d8a4f4a77124eedad9"
POLICY = ROOT / "policy/heuristic_walk.py"
COUNTS = {"train": 48, "val": 48, "test_frozen": 120}
REST = (0., 0., 0.)
KNEE_MIN = .12  # two 50 mm collision radii plus 20 mm clearance


def seeds():
    data = SPLITS.read_bytes()
    values = json.loads(data)
    if sha256(data).hexdigest() != SPLIT_HASH:
        raise ValueError("split manifest changed")
    if {k: len(v) for k, v in values.items()} != COUNTS:
        raise ValueError("invalid cohort size")
    unique = {n for group in values.values() for n in group}
    if len(unique) != sum(COUNTS.values()) or not all(type(n) is int and n > 0 for n in unique):
        raise ValueError("invalid or shared seeds")
    return values


def reserve(split, allow, folder, fingerprint):
    """Exclusive creation before any frozen scenario is materialized, across rates."""
    if split == "test_frozen":
        if not allow:
            raise PermissionError("blind set locked; acceptance only via --allow-frozen-test")
        with (folder/"test_frozen.lock").open("x") as f:
            json.dump(fingerprint, f)
    elif allow:
        raise ValueError("--allow-frozen-test applies only to test_frozen")


@dataclass(frozen=True)
class Scenario:
    name: str
    seed: int
    imu: int
    # Piecewise constant commands, each with an exclusive end time in seconds.
    segments: tuple
    force: int = 0
    degrees: int = 0
    onset: float = 0.
    width: float = 0.


def course(group):
    """Fixed balanced strata. Frozen cohort covers all 72 push combinations."""
    count = len(group)
    stationary = 12 if count == COUNTS["test_frozen"] else 6
    for i, seed in enumerate(group):
        imu = 200 if i % 4 == (i//4) % 4 else 500
        rng = np.random.default_rng([seed, 211])
        if i < stationary:
            yield Scenario("stand", seed, imu, ((4., REST),))
        elif i < 2*stationary:
            speed = (.2, .35, .5, .6, .7, .8)[i % 6]
            yield Scenario("start_stop", seed, imu,
                           ((.8, REST), (4.4, (speed, 0., 0.)), (7.4, REST)))
        elif i < 4*stationary:
            boundary = ((-.5, 0., 0.), (.8, 0., 0.), (0., -.4, 0.),
                        (0., .4, 0.), (0., 0., -1.), (0., 0., 1.))
            first = boundary[i % 6]
            second = tuple(rng.uniform([-.5, -.4, -1.], [.8, .4, 1.]))
            yield Scenario("omni", seed, imu,
                           ((.8, REST), (4., first), (7.8, second), (10.8, REST)))
        else:
            k = i - 4*stationary
            walking = k % 2
            strength = (k//2) % 3
            n = (count-4*stationary)//6
            direction = (k//6*(12//n) + strength + walking) % 12
            force = (60, 80, 100)[strength]
            if walking:
                segments = ((.6, REST), (5.8, (.35, 0., 0.)), (8.3, REST))
                onset = rng.uniform(2.2, 3.3)
            else:
                segments = ((5., REST),)
                onset = rng.uniform(1.1, 2.4)
            yield Scenario(f"push_{'walk' if walking else 'stand'}_{force}", seed, imu,
                           segments, force, 30*direction, float(onset), float(rng.uniform(.1, .2)))


def kinematics(rows, dt):
    """World +z is up. Signed horizontal distances in the moving torso yaw frame."""
    R = rows["torso_R"]
    yaw = np.unwrap(np.arctan2(R[:, 1, 0], R[:, 0, 0]))
    left = np.column_stack((-np.sin(yaw), np.cos(yaw)))
    axis = rows["foot_axis"]
    relative = np.arctan2(axis[:, :, 1], axis[:, :, 0]) - yaw[:, None]
    toe = np.rad2deg(np.arctan2(np.sin(relative), np.cos(relative)))*[1., -1.]

    def width(xyz):
        return np.sum((xyz[:, 0, :2]-xyz[:, 1, :2])*left, axis=1)

    v = np.diff(rows["torso_xyz"][:, :2], axis=0)/dt
    local = np.column_stack((v[:, 0]*left[:-1, 1] - v[:, 1]*left[:-1, 0],
                             np.sum(v*left[:-1], axis=1), np.diff(yaw)/dt))
    return yaw, toe, width(rows["sole_xyz"]), width(rows["knee_xyz"]), local


def coordination(q, command):
    """Use measured shoulder and waist joint motion, scaled by the commanded speed."""
    amount = min(1., hypot(*command[:2]) + .35*abs(command[2]))
    l, r, waist = q[:, 15], q[:, 22], q[:, 2]
    l, r = l-l.mean(), r-r.mean()
    amp = min(l.std(), r.std())
    return (amp > .02*amount and amp < .22*amount + .01
            and (l*r).mean() < -.55*l.std()*r.std()
            and .005*amount < waist.std() < .12)


def steady_ranges(scene, time, cmd):
    """Score each settled straight/standing segment separately from transients."""
    valid = (np.abs(cmd[:, 2]) <= .1) & (np.abs(cmd[:, 1]) < 1e-9)
    if scene.force:
        valid &= (time < scene.onset) | (time > scene.onset + scene.width + 1.5)
    start, last = 0., REST
    for until, goal in scene.segments:
        # Fixed physical-time command envelope, independent of the candidate.
        ramp = max(abs(b-a)/rate for a, b, rate in zip(last, goal, (.65, .45, 1.2)))
        selected = valid & (time >= start+ramp) & (time < until)
        if selected.any():
            yield selected
        start, last = until, goal


def posture(scene, rows, toe, width, knee, support):
    reasons, stats = [], []
    if width.min() < .10:
        reasons.append("foot_width")
    if knee.min() < KNEE_MIN:
        reasons.append("knee_width")
    if rows["leg_collision"].any():
        reasons.append("leg_contact")
    for mask in steady_ranges(scene, rows["time"], rows["cmd"]):
        p10, median = np.percentile(width[mask], [10, 50])
        if median < .20 or p10 < .18:
            reasons.append("steady_width")
        feet = []
        for side in range(2):
            angles = toe[mask & support[:, side], side]
            if not len(angles):
                feet.append(None)
                continue
            lo, mid, hi = np.percentile(angles, [5, 50, 95])
            if not (0 <= mid <= 10 and lo >= -2 and hi <= 14):
                reasons.append("support_yaw")
            feet.append([lo, mid, hi])
        if not any(feet):
            reasons.append("no_support")
        stats.append(dict(start=rows["time"][mask][0], end=rows["time"][mask][-1],
                          width_p10_m=p10, width_median_m=median, yaw_p05_50_95_deg=feet))
    return reasons, stats


def score(scene, log, fallen):
    a, dt = log.arrays(), log.metadata["dt"]
    time = a["time"]
    end = len(time)*dt
    yaw, toe, width, knee, vel = kinematics(a, dt)
    support = (a["foot_force"] @ log.normal) > 20.
    angles = toe[support]
    tilt = np.rad2deg(np.arccos(np.clip(a["torso_R"][:, 2, 2], -1., 1.)))
    complete = not fallen and len(time) == round(scene.segments[-1][0]/dt)
    reasons, steady = posture(scene, a, toe, width, knee, support)
    if not complete:
        reasons.append("fall")
    pushed = np.linalg.norm(a["push"], axis=1) > 0
    delivered = pushed.sum()*dt
    windows = []
    if scene.force and pushed.sum() != round(scene.width/dt):
        reasons.append("partial_push" if pushed.any() else "before_push")

    def window(at, length, goal, recovery=False):
        start, stop = round((at-length)/dt), round(at/dt)
        if stop > len(time):
            return
        velocity = vel[start:stop-1].mean(axis=0)
        error = np.abs(velocity - goal)
        tolerance = [.075+.15*abs(goal[0]), .07+.15*abs(goal[1]), .14+.15*abs(goal[2])]
        if np.any(error > tolerance):
            reasons.append("recovery" if recovery else "tracking")
        windows.append(dict(until=at, target=goal, measured=velocity.tolist()))
        if goal != REST and not recovery:
            if not coordination(a["q"][start:stop], goal):
                reasons.append("coordination")
            # Both feet must unload during locomotion; sliding in double support fails.
            single = support[start:stop]
            if not all(np.count_nonzero(single[:, k] & ~single[:, 1-k])*dt >= .04 for k in (0, 1)):
                reasons.append("no_steps")

    for until, goal in scene.segments:
        if goal != REST:
            window(until, 1.1, goal)
    if scene.force:
        goal = scene.segments[-2][1] if len(scene.segments) > 1 else REST
        window(scene.onset, .9, goal)
        window(scene.onset+scene.width+1.8, .8, goal, True)

    stop_speed = yaw_error = None
    if complete:
        tail = round(.6/dt)
        stop_speed = float(np.sqrt(np.mean(np.sum(vel[-tail:, :2]**2, axis=1))))
        # Nonzero turn commands are assessed by angular velocity in window().
        if not scene.force and not np.any(a["cmd"][:, 1:]):
            yaw_error = float(yaw[-1] - yaw[0])
        if stop_speed > .08 or np.ptp(yaw[-tail:]) > .05 or tilt[-tail:].max() > 10.:
            reasons.append("unsettled")
        if yaw_error is not None and abs(yaw_error) > .20:
            reasons.append("heading")
        if len(scene.segments) == 1 and not scene.force:
            drift = np.linalg.norm(a["torso_xyz"][:, :2] - a["torso_xyz"][0, :2], axis=1)
            if drift.max() > .12:
                reasons.append("stand_drift")

    return dict(name=scene.name, seed=scene.seed, imu_hz=scene.imu, passed=not reasons,
                reasons=sorted(set(reasons)), complete=complete, elapsed_s=end, steady=steady,
                peak_tilt_deg=float(tilt.max()), min_width_m=float(width.min()),
                min_knee_m=float(knee.min()), toe_range_deg=[float(angles.min()), float(angles.max())]
                if len(angles) else None, stop_rms=stop_speed, yaw_error_rad=yaw_error,
                force_n=scene.force, direction_deg=scene.degrees, push_at_s=scene.onset,
                push_width_s=scene.width, delivered_s=delivered, windows=windows)


def run_one(job, gains=None):
    scene, hz, directory, traces = job
    case = randomized(scene.seed, imu_hz=scene.imu)
    env = Environment(case, HeuristicWalk(**gains) if gains else None, hz=hz)
    ticks = round(scene.segments[-1][0]*hz)
    log = Telemetry(env, ticks, detail=traces != "none")
    index = 0
    for i in range(ticks):
        if i == round(scene.segments[index][0]*hz):
            index += 1
        if scene.force and i == round(scene.onset*hz):
            env.push(scene.degrees, scene.force, scene.width)
        env.step(scene.segments[index][1], log)
        if log.fallen():
            break
    result = score(scene, log, log.fallen())
    result["motor_peak_rad_s"] = float(np.max(env.motor_peak))
    result["joint_peaks"] = dict(zip(("torque_nm","velocity_rad_s","error_rad","raw_nm"),
                                     env.joint_peak.tolist()))
    result["joint_peaks"]["motor_rad_s"] = env.motor_peak.tolist()
    result["parallel_peak_nm"] = env.pair_peak_nm.tolist()
    if not result["motor_peak_rad_s"] <= 40.:
        result["reasons"].append("motor_overspeed")
        result["passed"] = False
    trace = None
    if traces == "all" or (traces == "failed" and not result["passed"]):
        trace = f"traces/{scene.name}_{scene.seed}.npz"
        log.save(directory/trace)
    result.update(trace=trace, conditions=asdict(case), schedule=scene.segments)
    return result


def summarize(results):
    def stats(rows):
        return dict(total=len(rows), passed=sum(r["passed"] for r in rows),
                    completed=sum(r["complete"] for r in rows),
                    reached_push=sum(r["force_n"] > 0 and "before_push" not in r["reasons"]
                                     and "partial_push" not in r["reasons"] for r in rows))
    groups = {k: stats([r for r in results if r["name"] == k])
              for k in dict.fromkeys(r["name"] for r in results)}
    return {**groups, "total": stats(results)}


def regression(previous, current):
    if any(previous[k] != current[k] for k in ("split", "hz", "suite_sha256")):
        raise ValueError("cannot compare different exams")
    old, new = previous["cases"], current["cases"]
    if [(r["seed"], r["name"]) for r in old] != [(r["seed"], r["name"]) for r in new]:
        raise ValueError("missing, changed or reordered cases")
    losses = []
    for a, b in zip(old, new):
        # Always retain the original per-seed comparison for diagnostics.
        if ((a["passed"] and not b["passed"]) or (a["complete"] and not b["complete"])
                or (a["complete"] and set(b["reasons"])-set(a["reasons"]))):
            losses.append(a["seed"])
    return losses


def gate(previous, report, strict):
    report["regressed_seeds"] = regression(previous, report) if previous else []
    report["regressed_buckets"] = [
        name for name, stats in report["summary"].items()
        if previous and stats["passed"] < previous["summary"][name]["passed"]]
    report["strict"] = strict
    if report["split"] == "test_frozen":
        return "FROZEN"
    if not previous:
        return "BASELINE"
    if strict and report["regressed_seeds"]:
        return "REJECT"
    if report["regressed_buckets"]:
        old, new = previous["summary"], report["summary"]
        protected = {"stand", "push_stand_60", "push_stand_80"}
        allow_one = (not strict and report["split"] == "train"
                     and new["total"]["passed"] > old["total"]["passed"]
                     and all(name not in protected and new[name]["total"] == 4
                             and new[name]["passed"] == old[name]["passed"]-1
                             for name in report["regressed_buckets"]))
        if not allow_one:
            return "REJECT"
    return "PASS"


def fingerprint(split, hz):
    files = [Path(__file__), SPLITS, XML, ROOT/"sim/env.py",
             ROOT/"sim/perturbations.py", ROOT/"eval/telemetry.py"]
    digests = {p.name: sha256(p.read_bytes()).hexdigest() for p in files}
    digests.update(mujoco=mj.__version__, numpy=np.__version__)
    limits = json.dumps([KP_MAX, KD_MAX, TORQUE_LIMITS, COMMAND_LIMITS]).encode()
    digests["elf3_joint_limits"] = sha256(limits).hexdigest()
    suite = sha256(json.dumps(digests, sort_keys=True).encode()).hexdigest()
    return dict(split=split, hz=hz, suite_sha256=suite, inputs=digests,
                kinematics_sha256=sha256((ROOT/"policy/kinematics.py").read_bytes()).hexdigest(),
                policy_sha256=sha256(POLICY.read_bytes()).hexdigest())


def table(report):
    lines = [f"# ELF3 · {report['split']} · {report['hz']} Hz", "",
             "| 工况 | 通过 | 完成全程 | 完整受推 | 总数 |", "|---|---:|---:|---:|---:|"]
    for k, v in report["summary"].items():
        applied = v["reached_push"] if k.startswith("push") or k == "total" else "—"
        lines.append(f"| {k} | {v['passed']} | {v['completed']} | {applied} | {v['total']} |")
    lines += ["", f"门禁结果为 **{report['gate']}**。完成全程只表示未触发跌倒终止。",
              "", "## 失败原因（可重复计数）", ""]
    lines.extend(f"- {name} × {n}" for name, n in report["failures"].items())
    lines += ["", "退步分桶为 " + (", ".join(report["regressed_buckets"]) or "无"),
              f"逐种子严格对比记录 {len(report['regressed_seeds'])} 项退步。"]
    lines += ["", f"策略 SHA-256 `{report['policy_sha256']}`",
              "", f"考卷 SHA-256 `{report['suite_sha256']}`", ""]
    return "\n".join(lines)


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False, ensure_ascii=False)+"\n")


def benchmark(split, hz, jobs, allow, traces="failed", strict=False):
    archive = ROOT/"exports"
    archive.mkdir(exist_ok=True)
    identity = fingerprint(split, hz)
    cohorts = seeds()
    frozen = archive/"phase1_frozen.json"
    strict = strict or frozen.exists()
    if split == "test_frozen":
        if not allow or not frozen.exists() or traces != "all":
            raise PermissionError("requires phase 1 acceptance, --allow-frozen-test and --traces all")
        authorized = json.loads(frozen.read_text())
        if any(authorized[k] != identity[k] for k in ("policy_sha256", "suite_sha256", "hz")):
            raise PermissionError("frozen candidate mismatch")
    expected = json.loads((archive/"suite.json").read_text())
    if expected["suite_sha256"] != identity["suite_sha256"]:
        raise ValueError("exam fingerprint changed")
    from eval.gate_a import require_pass
    require_pass(archive/"gate_a.json")
    reserve(split, allow, archive, identity)
    scenes = list(course(cohorts[split]))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    directory = ROOT/"logs"/f"{split}_{hz}Hz_{stamp}"
    (directory/"traces").mkdir(parents=True)
    shutil.copyfile(POLICY, directory/POLICY.name)
    shutil.copyfile(ROOT/"policy/kinematics.py", directory/"kinematics.py")
    write_json(directory/"manifest.json", identity)
    incumbent = archive/f"{split}_{hz}Hz"
    previous = None
    if incumbent.exists():
        previous = json.loads((incumbent/"scorecard.json").read_text())
        if previous["suite_sha256"] != identity["suite_sha256"]:
            raise ValueError("exam fingerprint changed; incumbent is not comparable")
    print(directory, flush=True)
    # Compile once before the WSL fork; each environment owns its mutable copy.
    template()
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        jobs_by_length = sorted(scenes, key=lambda s: -s.segments[-1][0])
        results = list(pool.map(run_one, [(s, hz, directory, traces) for s in jobs_by_length]))
    order = {s.seed: i for i, s in enumerate(scenes)}
    results.sort(key=lambda r: order[r["seed"]])
    if identity != fingerprint(split, hz):
        raise RuntimeError("code or model changed during the run")
    failed = [r for r in results if not r["passed"]]
    reasons = Counter(k for r in failed for k in r["reasons"])
    peaks = {k: np.max([r["joint_peaks"][k] for r in results],axis=0)
             for k in results[0]["joint_peaks"]}
    report = dict(**identity, cases=results, summary=summarize(results),
                  motor_peaks={name:{k:float(values[i]) for k,values in peaks.items()}
                               for i,name in enumerate(JOINTS)},
                  parallel_peak_nm=np.max([r["parallel_peak_nm"] for r in results],axis=0).tolist(),
                  failures=dict(reasons.most_common()), run=directory.name)
    report["traces"] = traces
    report["gate"] = gate(previous, report, strict)
    write_json(directory/"scorecard.json", report)
    write_json(directory/"failures.json", failed)
    (directory/"scorecard.md").write_text(table(report))
    print(table(report))
    if report["gate"] == "REJECT":
        return 1
    if previous is None or previous["policy_sha256"] != identity["policy_sha256"]:
        incumbent.mkdir(exist_ok=True)
        for filename in (POLICY.name, "kinematics.py", "manifest.json", "scorecard.json", "scorecard.md"):
            shutil.copyfile(directory/filename, incumbent/filename)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("split", choices=COUNTS)
    parser.add_argument("--hz", type=int, choices=CONTROL_HZ, default=DEFAULT_HZ)
    parser.add_argument("--jobs", type=int, choices=range(1, 17), default=12)
    parser.add_argument("--traces", choices=("all", "failed", "none"), default="failed")
    parser.add_argument("--strict", action="store_true", help="enforce per-seed regression checks")
    parser.add_argument("--allow-frozen-test", action="store_true",
                        help="one irreversible acceptance run, never for development")
    args = parser.parse_args()
    try:
        return benchmark(args.split, args.hz, args.jobs, args.allow_frozen_test, args.traces, args.strict)
    except (PermissionError, FileExistsError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
