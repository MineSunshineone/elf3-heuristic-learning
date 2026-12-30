"""Compare the upper-body rhythm against the stored three-harmonic reference."""
import numpy as np
from policy.heuristic_walk import HOLD, STANCE, HeuristicWalk, Observation


def test_upper_body_reference():
    # Aggregate first harmonics of waist, shoulder difference and elbow difference.
    spectrum = np.asarray([(0.1816684-0.0302275j), (-0.12626528-0.04332531j), (-0.09968918-0.01415278j)])
    obs = Observation((1., 0., 0., 0.), (0.,)*3, (0., 0., 9.81), STANCE,
                      (0.,)*31, HOLD, (0.,)*31)
    p = HeuristicWalk()
    # Isolate the retargeted harmonic from additional momentum compensation.
    p.arm_drive = p.counterturn = 0.
    # An out-of-envelope request must saturate the arm rhythm at 0.8 m/s.
    settled = round(.8/p.acceleration/.002) + 1
    for i in range(settled+450):
        q, _, _ = p.step(obs, (1., 0., 0.), .002)
        if i >= settled:
            assert p.velocity[0] == .8
            expected = .8*(spectrum*np.exp(1j*p.phase)).real*[.28, 1., 1.]
            np.testing.assert_allclose((np.subtract(q, HOLD))[[2, 15, 18]], expected, atol=.00008)
