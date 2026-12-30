"""Independent checks on the precondition and the encoder-only geometry."""
from dataclasses import fields
import json
import mujoco as mj
import numpy as np
import pytest

from eval.gate_a import CASES, SUITE, identity, scenario, Monitor
from policy.heuristic_walk import Gains, STANCE
from policy.kinematics import observe, inverse, local, yxz, I, world, sub
from search import tune


def test_gate_a_design():
    assert len(fields(Gains)) <= 45
    assert identity()["suite_sha256"] == SUITE
    cases = [scenario(i) for i in range(12)]
    assert len(CASES) == len({s.seed for s in cases}) == 12
    assert all(s.segments[-1][0] >= 8. and not s.force for s in cases)
    assert set((s.name,s.segments[1 if len(s.segments)>1 else 0][1]) for s in cases)==set(CASES)


def test_unqualified_search_stops_before_simulation(monkeypatch, tmp_path):
    monkeypatch.setattr(tune,"ROOT",tmp_path)
    with pytest.raises(RuntimeError):
        tune.require_gate()
    (tmp_path/"exports").mkdir()
    report = dict(**identity(),cases=[dict(passed=True,elapsed_s=8.) for _ in range(12)])
    report["cases"][7]["passed"] = False
    path = tmp_path/"exports"/"gate_a.json"
    path.write_text(json.dumps(report))
    with pytest.raises(RuntimeError):
        tune.require_gate()


def test_sensor_fk_and_velocity_match_mjcf():
    env = Monitor()
    m,d = env.model,env.data
    rng = np.random.default_rng(303)
    for _ in range(6):
        p,r,y = rng.uniform(-.16,.16,3)
        frame = yxz(I,p,r,y)
        mj.mju_mat2Quat(d.qpos[3:7],np.ascontiguousarray(np.array(frame).T).ravel())
        q = np.array(STANCE)+rng.uniform(-.12,.12,31)
        d.qpos[7:] = q
        d.qvel[3:] = rng.normal(size=34)
        mj.mj_forward(m,d)
        legs,com,_,_ = observe(q,d.qvel[6:],frame,world(frame,d.qvel[3:6]))
        pelvis = yxz(frame,*q[:3])
        np.testing.assert_allclose(com,d.subtree_com[1]-d.qpos[:3],atol=.005)
        for idx,leg in enumerate(legs):
            body = env.soles[idx]
            position = d.xpos[body]+d.xmat[body].reshape(3,3)@[.03,0.,-.04]
            np.testing.assert_allclose(leg.foot,position-d.qpos[:3],atol=1e-8)
            np.testing.assert_allclose(np.array(leg.frame).T,d.xmat[body].reshape(3,3),atol=1e-8)
            jac = np.empty((3,m.nv))
            mj.mj_jac(m,d,jac,None,position,body)
            np.testing.assert_allclose(leg.vfoot,jac@d.qvel,atol=1e-8)
            ik = inverse(local(pelvis,sub(leg.ankle,leg.hip)),tuple(local(pelvis,v) for v in leg.frame))
            np.testing.assert_allclose(ik,q[3+6*idx:9+6*idx],atol=1e-8)


def test_arm_and_ankle_encoders_participate():
    neutral = np.zeros(31)
    q = np.asarray(STANCE)
    _,_,v0,h0 = observe(q,neutral,I,(0.,)*3)
    for i in (7,8,13,14,*range(15,29)):
        dq = neutral.copy()
        dq[i] = 1.
        legs,_,v,h = observe(q,dq,I,(0.,)*3)
        if i >= 15:
            assert abs(h-h0)>1.e-9 and np.linalg.norm(sub(v,v0))>1.e-9
        else:
            assert np.linalg.norm(legs[int(i>8)].vfoot) > .03


def test_brake_transfer_uses_installed_pd_command():
    from eval.transfer import read_brake,transfer
    from sim.perturbations import Conditions
    q,kp,kd = read_brake()
    np.testing.assert_allclose(np.asarray(q)[[3,6,7,9,12,13]],[-.3,.6,-.3]*2)
    result,_ = transfer((q,kp,kd),Conditions())
    assert not result['fallen'] and not result['self_contact']
    data = result['first_half']
    assert data['first_target_or_ff_jump']==0.
    assert data['peak_motor_rad_s']<40. and data['parallel_fraction']<.85
    assert data['peak_tilt_deg']<10.


def test_cross_slope_weight_projection():
    from policy.heuristic_walk import Observation,HeuristicWalk,HOLD
    a = np.deg2rad(4.7)
    p = HeuristicWalk()
    obs = Observation((np.cos(a/2),np.sin(a/2),0.,0.),(0.,)*3,
                      (0.,9.81*np.sin(a),9.81*np.cos(a)),STANCE,(0.,)*31,HOLD,(0.,)*31)
    for _ in range(120):
        p.step(obs,(0.,0.,0.),.002)
    assert abs(p.slope_roll-a)<.006
    assert abs(p.weights[0]-.5)<.025


def test_continuation_matches_independent_dynamics():
    from search.window import clone
    from sim.env import Environment
    from sim.perturbations import randomized
    baseline=Environment(randomized(232))
    for _ in range(120):
        baseline.step()
    branch=clone(baseline)
    for _ in range(70):
        baseline.step((.3,0.,0.))
        branch.step((.3,0.,0.))
    assert not np.shares_memory(baseline.quat,branch.quat)
    np.testing.assert_array_equal(baseline.data.qpos,branch.data.qpos)
    np.testing.assert_array_equal(baseline.tau_raw,branch.tau_raw)


def test_rest_rescue_is_persistent_bounded_and_symmetric():
    from policy.heuristic_walk import HeuristicWalk,Observation,HOLD
    obs=Observation((1.,0.,0.,0.),(0.,)*3,(0.,0.,9.81),HOLD,(0.,)*31,HOLD,(0.,)*31)
    for side in (-1,1):
        p=HeuristicWalk()
        for _ in range(100):
            p.step(obs,(0.,)*3,.002)
        assert p.rescues==0
        p.risk=(.0,.14*side)
        p.step(obs,(0.,)*3,.002)
        assert p.rescues==0
        for _ in range(15):
            p.risk=(.0,.14*side)
            p.step(obs,(0.,)*3,.002)
        assert p.rescues==1 and np.sin(p.phase)*side>0.
        for _ in range(510):
            p.step(obs,(0.,)*3,.002)
        assert p.rescues==1 and p.blend==0.
