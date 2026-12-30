"""Checks against local robot_hw.c, mit_protocol.c, parallel_joint.cpp and ELF3 XML."""
import numpy as np
import pytest

from policy.heuristic_walk import (HeuristicWalk, Observation, HOLD, STANCE, KP_MAX, KD_MAX,
                                   TORQUE_LIMITS)
from sim.env import (Environment, PAIRS, MOTOR, JOINT, PAIR_MAX, PROTOCOL_KD,
                     DQ_STEP, quantize_dq, motor_gains)
from sim.perturbations import Conditions, Disturbances, LEG_SCALE, randomized
from eval.telemetry import Telemetry


def test_mit_packet_saturation_and_velocity():
    p, d = motor_gains(np.full(31, 801.), np.full(31, 24.))
    serial = np.delete(np.arange(31), PAIRS)
    np.testing.assert_array_equal(p[PAIRS], 0.)
    np.testing.assert_array_equal(d[PAIRS], 0.)
    np.testing.assert_array_equal(p[serial], 500.)
    np.testing.assert_array_equal(d[serial], PROTOCOL_KD[serial])
    assert d[2] == d[3] == d[6] == 20 and d[5] == d[28] == d[-1] == 5.
    codes = np.linspace(-45., 45., 4096)
    np.testing.assert_allclose(quantize_dq(codes), codes, atol=1e-12)
    assert np.max(abs(quantize_dq(codes+.01)-codes)) < 1e-11
    np.testing.assert_allclose(quantize_dq([-80., 80.]), [-45., 45.])
    assert DQ_STEP == pytest.approx(.021978, abs=1e-6)


def test_coupled_axis_one_millisecond_delay():
    # Unit basis independently obtained by calling parallel_torque_command on hardware sources.
    np.testing.assert_allclose(MOTOR @ [1,0,1,0,1,0],
                               [.49774943,-.49736699,-.49774943,.49736699,.49986919,-.49986919])
    np.testing.assert_allclose(MOTOR @ [0,1,0,1,0,1],
                               [.74662415,.74605049,.74662415,.74605049,.28898687,.28898687])
    e = Environment(hz=1000)
    previous = np.zeros(6)
    for _ in range(180):
        e.step()
        np.testing.assert_array_equal(e.parallel_nm, previous)
        expected = MOTOR @ np.clip(e.tau_raw, -e.capacity, e.capacity)[PAIRS]
        previous = np.clip(expected, -PAIR_MAX, PAIR_MAX)
        np.testing.assert_allclose(e.data.ctrl[PAIRS], (JOINT @ e.parallel_nm), atol=1e-12)
        np.testing.assert_array_equal(e.motor_kp[PAIRS], 0)
        np.testing.assert_array_equal(e.motor_kd[PAIRS], 0)
    np.testing.assert_array_equal(e.model.actuator_ctrlrange[:, 1], TORQUE_LIMITS)
    assert TORQUE_LIMITS[5] == TORQUE_LIMITS[15] == TORQUE_LIMITS[18] == 45
    assert TORQUE_LIMITS[17] == TORQUE_LIMITS[21] == TORQUE_LIMITS[-1] == 21


@pytest.mark.parametrize("count", [29, 31])
def test_deployment_envelope_head_and_gravity(count):
    p = HeuristicWalk()
    assert HOLD == STANCE
    previous = HOLD[:count]
    for i in range(700):
        obs = Observation((1.,0.,0.,0.), (0.,0.,0.), (0.,0.,9.81), STANCE[:count],
                          (0.,)*count, previous, tuple(np.subtract(previous, STANCE[:count])))
        q, kp, kd = p.step(obs, (0.,0.,0.) if i<100 else (1.2,.4,1.), .002)
        assert len(q) == len(kp) == len(kd) == len(p.tau_ff) == count
        assert np.all((np.array(kp) >= 0.) & (np.array(kp) <= KP_MAX[:count]))
        assert np.all((np.array(kd) >= 0.) & (np.array(kd) <= KD_MAX[:count]))
        if count==31:
            assert q[-2:] == p.tau_ff[-2:] == (0.,0.)
        if i==0:
            assert max(map(abs, p.tau_ff)) < .03
            assert np.max(abs(np.subtract(q, STANCE[:count]))) < 1e-9
        if i==90:
            np.testing.assert_allclose(q, STANCE[:count], atol=1e-9)
            assert abs(p.tau_ff[6]) == 10.77
            assert np.max(abs(np.divide(p.tau_ff,TORQUE_LIMITS[:count]))) < .1
        previous = q


def test_joint_losses_and_touchdown():
    a, b = Environment(randomized(19)), Environment(randomized(20))
    for e in (a,b):
        damping = e.model.dof_damping[6:]/LEG_SCALE
        friction = e.model.dof_frictionloss[6:]/LEG_SCALE
        assert ((.1<=damping)&(damping<=.6)).all()
        assert ((.2<=friction)&(friction<=1.2)).all()
        assert e.data.nf == 31
    assert not np.array_equal(a.model.dof_damping, b.model.dof_damping)
    e = Environment(Conditions(noise_scale=1.), hz=1000)
    e.data.qpos[2] += .004
    t = Telemetry(e, 100)
    for _ in range(100):
        e.step(recorder=t)
    first = np.flatnonzero(np.linalg.norm(t.rows["imu_shock"],axis=1)>0)[0]
    assert first > 0 and np.linalg.norm(t.rows["foot_force"][first])>0
    np.testing.assert_allclose(t.rows["imu_shock"][first+2], t.rows["imu_shock"][first]*.69**2)


def test_synthetic_overrange_gains_are_clamped_before_pd():
    class Bad(HeuristicWalk):
        def step(self, obs, cmd, dt):
            self.tau_ff = (999.,)*31
            return HOLD, (800.,)*31, (24.,)*31
    env = Environment(Conditions(delay_ms=(2,2)), Bad())
    env.step()
    np.testing.assert_array_equal(env.kp,KP_MAX)
    np.testing.assert_array_equal(env.kd,KD_MAX)
    np.testing.assert_array_equal(env.tau_ff[:29], TORQUE_LIMITS[:29])
    np.testing.assert_array_equal(env.tau_ff[29:],0.)
    assert (abs(env.parallel_nm)<=PAIR_MAX).all()
    assert (abs(env.data.ctrl)<=TORQUE_LIMITS).all()
