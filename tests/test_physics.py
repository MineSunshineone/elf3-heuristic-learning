"""Direct contract tests against installed ELF3, no published robot commands."""
import dataclasses
import os

import mujoco as mj
import numpy as np
import pytest

from eval.telemetry import Telemetry
from policy.heuristic_walk import (HOLD, JOINTS, POSITION_LIMITS,
                                   TORQUE_LIMITS, HeuristicWalk, Observation)
from sim.env import Environment, PAIR_MAX
from sim.perturbations import Conditions, randomized
from viewer.play_keyboard import Controls, Display


def test_flat_contract():
    e = Environment()
    m = e.model
    assert m.ncam == 0 and m.nu == 31 and m.nsensor == 3
    assert {m.sensor(i).name for i in range(m.nsensor)} == {
        "torso_ang_vel", "torso_quat", "torso_lin_acc"}
    site = m.site("imu_in_torso")
    assert site.bodyid[0] == m.body("torso_link").id
    np.testing.assert_array_equal(site.pos, 0)
    np.testing.assert_array_equal(site.quat, [1, 0, 0, 0])
    assert all("lidar" not in m.site(i).name for i in range(m.nsite))
    assert abs(m.body_mass.sum() - 43.22247589) < 1e-7
    np.testing.assert_allclose(m.jnt_range[1:], POSITION_LIMITS)


@pytest.mark.parametrize("left,right", [(.45, .45), (.73, .98), (1.15, 1.15)])
def test_actual_friction(left, right):
    e = Environment(Conditions(mu_left=left, mu_right=right))
    floor = e.model.geom("sim_floor").id
    for a, b in ((left, right), (.8, .65)):
        e.friction(a, b)
        assert e.model.geom_friction[floor, 0] == (a+b)/2
        touched = set()
        for _ in range(100):
            e.step()
            for contact in e.data.contact:
                if floor in contact.geom:
                    name = e.model.geom(int(sum(contact.geom) - floor)).name
                    assert "_foot" in name
                    touched.add(name)
                    mu = a if name.startswith("l_") else b
                    assert np.allclose(contact.friction[:2], mu, rtol=0, atol=1e-12)
        assert touched == {f"{s}_foot{i}_collision" for s in "lr" for i in range(1, 8)}


@pytest.mark.parametrize("p,r", [(5., 0.), (-5., 5.), (0., -5.)])
def test_slope_equivalence(p, r):
    case = Conditions(pitch_deg=p, roll_deg=r, yaw=1.17, xy=(.51, -.4))
    slope, level = Environment(case), Environment()
    R = slope.data.geom("sim_floor").xmat.reshape(3, 3)
    g = R.T @ slope.model.opt.gravity
    pitch, roll = np.deg2rad([p, r])
    np.testing.assert_allclose(g, -9.81*np.array([np.sin(pitch), np.cos(pitch)*np.sin(roll),
                                                np.cos(pitch)*np.cos(roll)]), atol=1e-10)
    # Rotate the whole initial-value problem into the plane frame. Compare actual
    # accelerations, with a small airborne gap to avoid contact solver thresholds.
    level.model.opt.gravity[:] = g
    for e in (level, slope):
        e.data.qpos[:3] += .01*e.data.geom("sim_floor").xmat[2::3]
        mj.mj_forward(e.model, e.data)
        assert e.data.ncon == 0
    np.testing.assert_allclose(R.T @ slope.data.qacc[:3], level.data.qacc[:3], atol=1e-9)
    np.testing.assert_allclose(slope.data.qacc[3:], level.data.qacc[3:], atol=1e-9)
    # Static force balance on each slope must use the actual tilted floor.
    for _ in range(70):
        slope.step()
    assert slope.data.ncon > 0
    np.testing.assert_allclose(slope.data.contact[0].frame[:3], R[:, 2], atol=1e-9)


def test_rates_delay_sensors_and_limits(tmp_path):
    class Probe(HeuristicWalk):
        def reset(self):
            super().reset()
            self.calls = []

        def step(self, obs, cmd, dt):
            self.calls.append((obs, dt))
            return super().step(obs, cmd, dt)

    probe = Probe()
    e = Environment(randomized(1234), probe)
    trace = Telemetry(e, 500)
    for i in range(500):
        if i == 200:
            e.push(90, 80, .15)
        e.step((.1, 0., 0.), trace)
    path = tmp_path/"sensors.npz"
    trace.save(path)
    assert len(probe.calls) == 500 and e.tick == 500 and abs(e.data.time - 1) < 1e-12
    with np.load(path, allow_pickle=False) as saved:
        a = dict(saved)
        assert tuple(a["joints"]) == JOINTS
        np.testing.assert_allclose(np.diff(a["time"]), .002, atol=1e-14)
        assert a["foot_force"].shape == (500, 2, 3)
        for key in ("q_ref", "q", "dq", "ddq", "tau_raw", "tau", "power"):
            assert a[key].shape == (500, 31) and np.isfinite(a[key]).all()
        np.testing.assert_allclose(a["power"], a["tau"]*a["dq"])
        np.testing.assert_allclose(a["q"][1:]-a["q"][:-1],
                                   .001*(a["dq_after_ms"][:-1]+a["dq"][1:]), atol=1e-10)
        np.testing.assert_allclose(a["tau_raw"], a["motor_gain"]*(
            a["kp"]*(a["q_ref"]-a["q_meas"]) - a["kd"]*a["dq_meas"])+a["tau_ff"])
        assert (np.abs(a["tau"]) <= np.array(TORQUE_LIMITS)+1e-10).all()
        assert (np.abs(a["parallel_nm"]) <= PAIR_MAX).all()
        assert np.all(a["q_ref"] >= np.array(POSITION_LIMITS)[:, 0])
        assert np.all(a["q_ref"] <= np.array(POSITION_LIMITS)[:, 1])
        latency_ms = a["delay_ticks"].sum(axis=1)*a["dt"]*1000
        assert (latency_ms.min(), latency_ms.max()) == (2, 8)
        assert set(f.name for f in dataclasses.fields(Observation)) == {
            "quat", "gyro", "accel", "q", "dq", "q_ref", "error"}
        arrived = {}
        for i, (obs, dt) in enumerate(probe.calls):
            assert dt == .002 and type(obs) is Observation
            latency, travel = map(int, a["delay_ticks"][i])
            sample = i-latency
            assert a["obs_tick"][i] == sample
            for key, name in (("q_meas", "q"), ("dq_meas", "dq"), ("imu_accel", "accel"),
                              ("imu_quat", "quat"), ("imu_gyro", "gyro")):
                expected = a[key][sample] if sample >= 0 else a["reset_"+key]
                np.testing.assert_array_equal(getattr(obs, name), expected)
            np.testing.assert_array_equal(obs.q_ref, a["q_sent"][i-1] if i else HOLD)
            np.testing.assert_array_equal(obs.error, np.subtract(obs.q_ref, obs.q))
            arrived[i+travel] = i
        last = -1
        for i in range(500):
            last = arrived.get(i, last)
            assert a["action_tick"][i] == last
            np.testing.assert_array_equal(a["q_ref"][i], a["q_sent"][last] if last >= 0 else HOLD)
        np.testing.assert_allclose(np.linalg.norm(a["push"], axis=1),
                                   np.r_[np.zeros(200), np.full(75, 80.), np.zeros(225)])
        with pytest.raises(ValueError):
            HeuristicWalk().step(probe.calls[0][0], (0, 0, 0), .02)
        with pytest.raises(ValueError):
            HeuristicWalk().step({}, (0, 0, 0), .02)


def test_keyboard():
    c, e = Controls(), Environment()
    for key in "WAQ":
        c.key(ord(key), e)
    assert c.cmd == [.1, .1, .2]
    for key in "SDE":
        c.key(ord(key), e)
    assert c.cmd == [0., 0., 0.]
    for key in "WW 3]]]PM":
        c.key(ord(key), e)
    e.step()
    assert c.cmd == [0., 0., 0.] and e.mu == (1., 1.)
    np.testing.assert_allclose(e.data.xfrc_applied[e.pelvis, :3], [0, 100, 0], atol=1e-9)


@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="requires live WSLg display")
def test_live_viewer_equivalence():
    case = randomized(450)
    headless, live = Environment(case), Environment(case)
    controls = Controls()
    view = Display(live)
    try:
        assert view.model is not live.model and view.data is not live.data
        assert view.window.is_running()
        for i in range(600):
            for env in (headless, live):
                if i == 100:
                    env.push(120, 100, .16)
                if i == 240:
                    env.friction(.6, .8)
                env.step((.1 if i >= 300 else 0., 0., 0.))
            if i % 10 == 0:
                view.data.xfrc_applied[:] = 12345.
                view.model.opt.gravity[:] = 0.
                view.draw(live, controls)
            for name in ("qpos", "qvel", "ctrl", "xfrc_applied", "qacc"):
                np.testing.assert_array_equal(getattr(headless.data, name), getattr(live.data, name))
        assert view.window.is_running()
    finally:
        view.window.close()


@pytest.mark.parametrize("hz,imu", [(500, 500), (500, 200), (1000, 500), (1000, 200)])
def test_multirate_and_12ms_jitter(hz, imu):
    e = Environment(Conditions(seed=104, imu_hz=imu, delay_ms=(2, 12), noise_scale=.5), hz=hz)
    log = Telemetry(e, hz)
    for _ in range(hz):
        e.step(recorder=log)
    rows = log.arrays()
    assert abs(e.data.time-1) < 1e-12 and len(rows["time"]) == hz
    assert e.model.opt.timestep == .001 and e.motor_tick == 1000
    np.testing.assert_array_equal(np.unique(rows["imu_source_ms"]), np.arange(imu)*1000/imu)
    source = rows["imu_tick"].astype(int)
    np.testing.assert_array_equal(np.unique(source), np.ceil(np.arange(imu)*hz/imu))
    for key in ("imu_accel", "imu_gyro", "imu_quat"):
        np.testing.assert_array_equal(rows[key], rows[key][source])
    issued = rows["action_tick"].astype(int)
    assert np.all(np.diff(issued) >= 0) and np.all(np.diff(rows["obs_tick"]) >= 0)
    i = np.where(issued >= 0)[0]
    age_ms = (i-rows["obs_tick"][issued[i]])*1000/hz
    assert age_ms.min() == 2 and age_ms.max() == 12
    assert not log.fallen()


def test_all_channels_saturate_and_reset():
    class Saturate:
        def reset(self):
            self.sign = 1
            self.tau_ff = (0.,)*31

        def step(self, obs, cmd, dt):
            self.sign *= -1
            self.tau_ff = (self.sign*500.,)*31
            return (self.sign*10.,)*31, (999.,)*31, (99.,)*31

    e = Environment(Conditions(delay_ms=(2, 2)), Saturate())
    lo, hi = np.asarray(POSITION_LIMITS).T
    lo[-2:] = hi[-2:] = 0.
    for limit in (lo, hi):
        e.step()
        np.testing.assert_array_equal(e.q_ref, limit)
        assert (np.abs(e.tau_raw[:29]) > TORQUE_LIMITS[:29]).all()
        np.testing.assert_array_equal(e.tau_ff[29:], 0.)
        assert (np.abs(e.data.qfrc_actuator[6:]) <= TORQUE_LIMITS).all()
        assert (np.abs(e.parallel_nm) <= PAIR_MAX).all()
        assert (np.abs(e.data.qfrc_actuator[6:35]) < np.abs(e.tau_raw[:29])).all()


def test_seed_replay_and_push_width():
    a, b = (Environment(randomized(102, imu_hz=200)) for _ in range(2))
    first, second = Telemetry(a, 300), Telemetry(b, 300)
    for i in range(300):
        for env, log in ((a, first), (b, second)):
            if i == 120:
                env.push(210, 80, .12)
            env.step((.15 if i >= 200 else 0., 0., 0.), log)
    for key in first.rows:
        np.testing.assert_array_equal(first.rows[key], second.rows[key])
    force = first.rows["push"]
    np.testing.assert_allclose(np.linalg.norm(force, axis=1),
                               np.r_[np.zeros(120), np.full(60, 80.), np.zeros(120)])
    direction = first.rows["torso_R"][120, :, 0]
    expected = np.arctan2(direction[1], direction[0]) + np.deg2rad(210)
    np.testing.assert_allclose(force[120], [80*np.cos(expected), 80*np.sin(expected), 0.])


@pytest.mark.parametrize("pitch,roll", [(5, 5), (-5, 5), (0, -5), (5, 0)])
def test_tilted_plane_all_capsules(pitch, roll):
    e = Environment(Conditions(yaw=.18, xy=(-1.7, 1.9), pitch_deg=pitch, roll_deg=roll))
    m, d = e.model, e.data
    d.qpos[2] -= .003
    mj.mj_forward(m, d)
    floor = m.geom("sim_floor").id
    seen = {int(sum(c.geom)-floor) for c in d.contact if floor in c.geom}
    expected = {m.geom(f"{s}_foot{i}_collision").id for s in "lr" for i in range(1, 8)}
    for g in expected:
        assert mj.mj_geomDistance(m, d, floor, g, .1, None) < 0.
    assert seen == expected


def test_visible_plane_matches_physics():
    from viewer.terrain import draw_surface
    for pitch, roll in [(4., -5.), (-5., 4.), (0., 0.)]:
        e = Environment(Conditions(yaw=-2., xy=(1.7,-1.5), pitch_deg=pitch, roll_deg=roll))
        for _ in range(75):
            e.step()
        scene = mj.MjvScene(e.model, maxgeom=256)
        draw_surface(scene, e)
        surface, physics = scene.geoms[0], e.data.geom("sim_floor")
        normal = physics.xmat[2::3]
        np.testing.assert_allclose(surface.mat[:, 2], normal, atol=1e-7)
        assert abs((surface.pos - physics.xpos) @ normal + surface.size[2]) < 1e-6
        n = sum("_foot" in e.model.geom(int(sum(c.geom) - physics.id)).name
                for c in e.data.contact if physics.id in c.geom)
        assert n == sum(g.type == mj.mjtGeom.mjGEOM_SPHERE for g in scene.geoms[:scene.ngeom])
