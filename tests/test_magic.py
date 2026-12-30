"""Exercise the single-file export against sensor packets from the reference loop."""
import math

import pytest

import magic
from docs.stride import f as stride
from policy.heuristic_walk import HeuristicWalk, POSITION_LIMITS
from sim.env import Environment
from sim.perturbations import randomized


@pytest.mark.parametrize("hz,n", [(500, 31), (1000, 29)])
def test_export_matches_controller(hz, n):
    class Paired(HeuristicWalk):
        def step(self, obs, cmd, dt):
            t = self.elapsed
            packet = super().step(obs, cmd, dt)
            actual = magic.f(t, *cmd, obs.quat, obs.gyro, obs.accel,
                             obs.q[:n], obs.dq[:n], obs.q_ref[:n], dt)
            assert actual == tuple(a[:n] for a in (*packet, self.tau_ff))
            return packet

    env = Environment(randomized(193, imu_hz=200), Paired(), hz=hz)
    for command in [(0., 0., 0.), (.6, .1, .5), (-.2, -.2, -.8), (0., 0., 0.)]:
        for _ in range(hz // 2):
            env.step(command)


def test_stride_sketch():
    for v in (.2, .4, .6, .8):
        for k in range(500):
            q = stride(k * .002, v)
            assert len(q) == 31 and q[-2:] == [0, 0]
            assert math.isclose(q[15] + q[22], .212)
            assert all(lo <= x <= hi for (lo, hi), x in zip(POSITION_LIMITS, q))
