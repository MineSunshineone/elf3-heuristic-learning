"""Boundary tests with synthetic inputs, independent of the three seed lists."""
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest

import eval.benchmark as exam
from eval.benchmark import REST, Scenario, gate, posture, run_one, score, summarize
from eval.telemetry import Telemetry
from sim.env import Environment
from sim.perturbations import Conditions


def test_posture_percentiles_and_exclusions():
    scene = Scenario("stand", 1, 500, ((4., REST),))
    time = np.arange(2000)/500
    rows = dict(time=time, cmd=np.zeros((len(time), 3)), leg_collision=np.zeros(len(time)))
    angles = np.full((len(time), 2), 5.)
    width = np.full_like(time, .20)
    knee = np.full_like(time, .12)
    support = np.ones_like(angles, dtype=bool)

    def reasons(s=scene):
        return posture(s, rows, angles, width, knee, support)[0]

    angles[:50, 0] = -10.
    width[:50] = .10
    assert not reasons()
    angles[:180, 0] = -2.1
    assert reasons() == ["support_yaw"]
    angles[:180, 0] = -2.
    assert not reasons()
    angles[:180, 1] = 14.1
    assert reasons() == ["support_yaw"]
    angles[:180, 1] = 14.
    assert not reasons()
    width[:300] = .17
    assert reasons() == ["steady_width"]
    width[:] = .19
    assert reasons() == ["steady_width"]
    width[:] = .21
    # Turn, side step and recovery admit a transient, but never a crossing.
    disturbance = (time>=1.) & (time<=2.6)
    angles[disturbance] = 23.
    width[disturbance] = .11
    assert {"steady_width","support_yaw"} == set(reasons())
    push = replace(scene, force=80, onset=1., width=.1)
    assert not reasons(push)
    for cmd in ((0, 0, .11), (0, -.4, 0)):
        rows["cmd"][disturbance] = cmd
        assert not reasons()
    width[560] = .099
    knee[561] = .119
    rows["leg_collision"][562] = 1
    assert set(reasons(push)) == {"leg_contact", "knee_width", "foot_width"}


def test_heading_free_after_push_or_turn():
    e = Environment()
    log = Telemetry(e, 1000)
    for _ in range(1000):
        e.step(recorder=log)
    scene = Scenario("stand", 1, 500, ((2., REST),))
    for drift, expected in ((.19, False), (.21, True)):
        yaw = np.minimum(log.rows["time"], 1)*drift
        log.rows["torso_R"][:, 0, 0] = np.cos(yaw)
        log.rows["torso_R"][:, 1, 0] = np.sin(yaw)
        assert ("heading" in score(scene, log, False)["reasons"]) == expected
    assert "heading" not in score(replace(scene, force=60, onset=1., width=.1), log, False)["reasons"]
    log.rows["cmd"][:, 2] = 1.
    result = score(replace(scene, segments=((2., (0., 0., 1.)),)), log, False)
    assert "heading" not in result["reasons"] and "tracking" in result["reasons"]


def test_bucket_gate_and_strict_mode():
    def report(winners):
        rows = [dict(name="stand" if k<2 else "omni", seed=k, passed=k in winners,
                     complete=True, force_n=0, reasons=[] if k in winners else ["tracking"])
                for k in range(4)]
        return dict(split="val", hz=500, suite_sha256="exam", cases=rows, summary=summarize(rows))
    previous = report([0, 2])
    candidate = report([1, 2, 3])
    assert gate(previous, candidate, False) == "PASS"
    assert candidate["regressed_seeds"] == [0]
    assert gate(previous, candidate, True) == "REJECT"
    assert gate(previous, report([0, 1]), False) == "REJECT"
    assert gate(previous, report([2]), False) == "REJECT"


@pytest.mark.parametrize("mode", ["all", "failed", "none"])
def test_trace_persistence(tmp_path, monkeypatch, mode):
    monkeypatch.setattr(exam, "randomized", lambda *a, **kw: Conditions())
    (tmp_path/"traces").mkdir()
    for passed in (True, False):
        scene = Scenario("stand", int(passed), 500, ((.8, REST),), 0 if passed else 80, 0, 1., .1)
        result = run_one((scene, 500, tmp_path, mode))
        assert result["passed"] == passed
        expected = mode == "all" or (mode == "failed" and not passed)
        assert bool(result["trace"]) == expected
        target = tmp_path/"traces"/f"stand_{scene.seed}.npz"
        assert target.exists() == expected
        if expected:
            with np.load(target, allow_pickle=False) as a:
                assert a["time"].size == 400 and a["dt"] == .002
