from dataclasses import asdict
from pathlib import Path

import mujoco as mj
import numpy as np
import pytest

from eval.benchmark import POLICY, course, gate, seeds, summarize
from eval.telemetry import Telemetry
from policy.heuristic_walk import Gains, HeuristicWalk
from search.tune import GROUPS, render_defaults, train_screen
from sim.env import Environment
from sim.perturbations import Conditions


def comparison(split, passes):
    cases = []
    for bucket, count in passes.items():
        for i in range(4 if "push_" in bucket else 6):
            cases.append(dict(name=bucket, seed=len(cases), force_n=0, complete=True,
                              passed=i<count, reasons=[] if i<count else ["tracking"]))
    return dict(split=split, hz=500, suite_sha256="exam", cases=cases, summary=summarize(cases))


@pytest.mark.parametrize("split,strict,expected", [
    ("train", False, "PASS"), ("val", False, "REJECT"), ("train", True, "REJECT")])
def test_one_temporary_loss(split, strict, expected):
    counts = dict(stand=6, push_stand_60=4, push_stand_80=4, push_walk_80=2, push_walk_60=1)
    source = comparison(split, counts)
    target = comparison(split, dict(counts, push_walk_80=1, push_walk_60=4))
    assert gate(source, target, strict) == expected
    assert target["regressed_buckets"] == ["push_walk_80"]
    for name in ("stand", "push_stand_60", "push_stand_80"):
        bad = comparison(split, {**counts, name: counts[name]-1, "push_walk_60": 4})
        assert gate(source, bad, strict) == "REJECT"
    assert gate(source, comparison(split, dict(counts, push_walk_80=0, push_walk_60=4)), strict) == "REJECT"
    assert gate(source, comparison(split, dict(counts, push_walk_80=1, push_walk_60=2)), strict) == "REJECT"


def test_search_is_train_only():
    rng = np.random.default_rng(304)
    training = list(course(seeds()["train"]))
    source = dict(split="train", cases=[dict(seed=s.seed, passed=False) for s in training])
    for group, space in GROUPS.items():
        selection = train_screen(group, source, rng)
        assert 6 <= len(space) <= 12
        assert set(space) <= set(asdict(Gains()))
        assert len(selection) == 12 and all(s in training for s in selection)
        assert len(set(s.seed for s in selection)) == 12
        assert all(s.name == "stand" for s in selection[-4:])
    with pytest.raises(ValueError):
        train_screen("omni", dict(source, split="val"), rng)


def test_writeback_only_numeric_default():
    original = POLICY.read_text()
    changed = render_defaults(original, {"stride_gain": .2612345})
    diff = [(a,b) for a,b in zip(original.splitlines(), changed.splitlines()) if a != b]
    assert len(diff) == 1 and diff[0][1].strip() == "stride_gain: float = 0.2612345"
    with pytest.raises(KeyError):
        render_defaults(original, {"step": 1.})
    with pytest.raises(ValueError):
        render_defaults(original, {"step_rate": np.nan})
    assert POLICY.read_text() == original


def test_scoring_fast_path_and_contact_projection():
    env = Environment(Conditions(pitch_deg=-2., roll_deg=3., imu_hz=200), hz=1000)
    lean, full = Telemetry(env, 800, detail=False), Telemetry(env, 800)
    for i in range(800):
        cmd = (.3 if i>300 else 0., 0., 0.)
        env.step(cmd, full)
        lean.record(env, cmd)
        if i % 10 == 0:
            force = full.rows["foot_force"][i].copy()
            load = full.rows["sole_load"][i].copy()
            full._contacts(env.model, env.data, i)
            np.testing.assert_allclose(full.rows["foot_force"][i], force, atol=1e-9)
            np.testing.assert_allclose(full.rows["sole_load"][i], load, atol=1e-9)
    for key in lean.rows:
        np.testing.assert_allclose(full.rows[key], lean.rows[key], atol=1e-9)
    assert not set(("ddq","power","q_sent")) & lean.rows.keys()
