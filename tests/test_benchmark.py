from copy import deepcopy
from dataclasses import replace
import json

import numpy as np
import pytest

from eval.benchmark import (REST, Scenario, coordination, course, regression, reserve, score, seeds)
from eval.telemetry import Telemetry
from policy.heuristic_walk import HOLD, HeuristicWalk, Observation, POSITION_LIMITS, STANCE
from sim.env import Environment
from sim.perturbations import Conditions, randomized


def test_partition_and_coverage():
    groups = seeds()
    assert [len(groups[k]) for k in ("train", "val", "test_frozen")] == [48, 48, 120]
    assert len(set(sum(groups.values(), []))) == 216
    # Synthetic identifiers only. Never instantiate a blind scenario in development.
    for n in (48, 120):
        cases = list(course(range(n)))
        assert sum(s.imu == 200 for s in cases) == n//4
        for mode in ("walk", "stand"):
            pushes = [s for s in cases if s.name.startswith("push_"+mode)]
            assert {s.degrees for s in pushes} == set(range(0, 360, 30))
            assert all(.1 <= s.width <= .2 for s in pushes)
            for strength in (60, 80, 100):
                assert len({s.degrees for s in pushes if s.force == strength}) == (4 if n==48 else 12)
        cmd = np.array([s.segments[1][1] for s in cases if s.name == "omni"])
        np.testing.assert_array_equal(cmd.min(axis=0), [-.5, -.4, -1.])
        np.testing.assert_array_equal(cmd.max(axis=0), [.8, .4, 1.])
        starts = [s.segments[1][1][0] for s in cases if s.name == "start_stop"]
        assert starts == [.2,.35,.5,.6,.7,.8]*(n//48)


def test_frozen_guard(tmp_path):
    with pytest.raises(PermissionError):
        reserve("test_frozen", False, tmp_path, {})
    with pytest.raises(ValueError):
        reserve("train", True, tmp_path, {})
    assert not list(tmp_path.iterdir())
    reserve("test_frozen", True, tmp_path, {"mock": True})
    with pytest.raises(FileExistsError):
        reserve("test_frozen", True, tmp_path, {})
    assert json.loads((tmp_path/"test_frozen.lock").read_text()) == {"mock": True}


def test_zero_regression():
    a = dict(split="train", hz=500, suite_sha256="exam",
             cases=[dict(seed=i, name="stand", passed=i==1, complete=True,
                         reasons=[] if i==1 else ["heading"]) for i in (1, 2)])
    b = deepcopy(a)
    assert not regression(a, b)
    b["cases"][0].update(passed=False, reasons=["foot_width"])
    b["cases"][1].update(passed=True, reasons=[])
    assert regression(a, b) == [1]  # equal total, different seeds
    with pytest.raises(ValueError):
        regression(a, dict(b, split="val"))
    with pytest.raises(ValueError):
        regression(a, dict(b, suite_sha256="changed"))
    with pytest.raises(ValueError):
        regression(a, dict(b, cases=[]))


def test_domain_and_actuator_bounds():
    for i in range(64):
        c = randomized(i)
        assert c == randomized(i)
        assert max(abs(c.pitch_deg), abs(c.roll_deg)) <= 5 and abs(c.payload_kg) <= 4
        assert max(map(abs, c.torso_com_m)) <= .03
        assert .45 <= c.mu_left <= 1.15 and .45 <= c.mu_right <= 1.15
        assert abs(c.mu_left-c.mu_right) <= .25
    c = randomized(9)
    e = Environment(c)
    assert abs(e.model.body_mass.sum() - 43.22247589 - c.payload_kg) < 1e-8
    np.testing.assert_allclose(e.model.body("torso_link").ipos - Environment().model.body("torso_link").ipos,
                               c.torso_com_m)
    for scale in (e.effects.capacity, e.effects.gain):
        assert (.85 <= scale).all() and (scale <= 1.15).all()
    for bad in (replace(c, mu_left=0.), replace(c, delay_ms=(0, 12)), replace(c, imu_hz=300)):
        with pytest.raises(ValueError):
            Environment(bad)


def test_hard_posture_gates():
    # Starting almost opposite world +X checks heading wrap and the signed widths.
    e = Environment(Conditions(yaw=3.12, xy=(1.4, -1.1)))
    log = Telemetry(e, 500)
    for _ in range(500):
        e.step(recorder=log)
    scene = Scenario("stand", 0, 500, ((1., REST),))
    result = score(scene, log, False)
    assert result["passed"], result
    a = log.arrays()
    assert np.allclose(a["sole_load"].sum(axis=2), a["foot_force"] @ log.normal)
    assert abs(a["foot_force"][-100:, :, 2].sum(axis=1).mean() - 43.22247589*9.81) < 1.
    for key, reason in (("knee_xyz", "knee_width"), ("sole_xyz", "foot_width")):
        original = a[key][250, 0].copy()
        a[key][250, 0] = a[key][250, 1]
        assert score(scene, log, False)["reasons"] == [reason]
        a[key][250, 0] = original
    a["leg_collision"][250] = 1
    assert score(scene, log, False)["reasons"] == ["leg_contact"]
    a["leg_collision"][250] = 0
    for deg in (-1, 11):
        angle = 3.12 + np.deg2rad(deg)
        a["foot_axis"][:, 0] = [np.cos(angle), np.sin(angle), 0]
        assert score(scene, log, False)["reasons"] == ["support_yaw"]


def test_coordination_and_physical_time():
    obs = Observation((1., 0., 0., 0.), (0., 0., 0.), (0., 0., 9.81),
                      STANCE, (0.,)*31, HOLD, tuple(np.subtract(HOLD, STANCE)))
    swings = []
    for speed in (.35, .7):
        history = []
        for hz in (500, 1000):
            p = HeuristicWalk()
            cmd = (speed, 0., 0.)
            q = np.asarray([p.step(obs, cmd, 1./hz)[0] for _ in range(3*hz)])
            assert np.all(q >= np.array(POSITION_LIMITS)[:, 0])
            assert np.all(q <= np.array(POSITION_LIMITS)[:, 1])
            p.reset()
            np.testing.assert_array_equal(p.step(obs, cmd, 1./hz)[0], q[0])
            assert coordination(q[-hz:], cmd)
            history.append(q[-1])
        np.testing.assert_allclose(*history, atol=.002)
        swings.append(q[-hz:, 15].std())
        q[:, 22] = q[:, 15]
        assert not coordination(q[-hz:], cmd)
    assert swings[1] > 1.5*swings[0]
