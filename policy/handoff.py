"""Smooth transfer from a known standing command, in joint coordinates only."""
from policy.heuristic_walk import HeuristicWalk


class BrakeTransfer:
    """Cross-fade the outgoing q, kp, kd and zero feedforward over half a second."""
    def __init__(self, brake):
        self.brake = tuple(tuple(x) for x in brake)
        self.walk = HeuristicWalk()
        self.reset()

    def reset(self):
        self.walk.reset()
        self.elapsed = 0.
        self.tau_ff = (0.,)*len(self.brake[0])

    def step(self,obs,cmd,dt):
        s = min(1.,self.elapsed/.5)
        self.elapsed += dt
        frame = self.walk.step(obs,cmd if s==1. else (0.,0.,0.),dt)
        if s==1.:
            self.tau_ff = self.walk.tau_ff
            return frame
        # Minimum jerk, with zero slope and curvature at both endpoints.
        u = s**3*(10.+s*(6.*s-15.))
        self.tau_ff = tuple(u*t for t in self.walk.tau_ff)
        return tuple(tuple(a+u*(b-a) for a,b in zip(old,new)) for old,new in zip(self.brake,frame))
