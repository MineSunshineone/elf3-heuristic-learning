"""Episode physics, independent sensor, actuator and transport randomness."""
from dataclasses import dataclass
from math import cos, radians, sin

import mujoco as mj
import numpy as np

from policy.heuristic_walk import IMU_HZ, heading

LEG_SCALE = np.array([1., 1., 1.] + [1., 1., .7, 1., .32, .20]*2
                     + [.40, .40, .20, .40, .15, .15, .15]*2 + [.12, .12])


@dataclass(frozen=True)
class Conditions:
    seed: int = 0
    mu_left: float = .8
    mu_right: float = .8
    pitch_deg: float = 0.
    roll_deg: float = 0.
    payload_kg: float = 0.
    torso_com_m: tuple = (0., 0., 0.)
    xy: tuple = (0., 0.)
    yaw: float = 0.
    joint_jitter: float = 0.
    noise_scale: float = 0.
    motor_spread: float = 0.
    delay_ms: tuple = (2, 8)
    imu_hz: int = 500


    drivetrain_noise: bool = False
def randomized(seed, *, imu_hz=500):
    rng = np.random.default_rng(seed)
    u = rng.uniform
    left = u(.45, 1.15)
    return Conditions(seed, left, u(max(.45, left-.25), min(1.15, left+.25)),
                      u(-5, 5), u(-5, 5), u(-4, 4), tuple(u(-.03, .03, 3)),
                      tuple(u(-2, 2, 2)), u(-np.pi, np.pi), u(.002, .012),
                      u(.5, 1.), .15, (2, 8), imu_hz, True)


def set_friction(model, left, right):
    if not (.45 <= left <= 1.15 and .45 <= right <= 1.15 and abs(left-right) <= .25000001):
        raise ValueError("invalid sole friction")
    floor = model.geom("sim_floor")
    floor.friction[0] = (left + right)/2
    for side, mu in zip("lr", (left, right)):
        for n in range(1, 8):
            sole = model.geom(f"{side}_foot{n}_collision")
            if sole.priority[0] != 1 or floor.priority[0] >= 1:
                raise ValueError("unexpected contact priority")
            sole.friction[0] = mu


def configure(model, data, case, stance, jitter):
    """Slope rises in local +x/+y for positive pitch/roll. World gravity stays vertical."""
    set_friction(model, case.mu_left, case.mu_right)
    # Drivetrain losses are active in the MuJoCo equations, including stiction.
    rng = np.random.default_rng([case.seed, 803])
    model.dof_damping[6:] = LEG_SCALE*(rng.uniform(.1, .6, 31) if case.drivetrain_noise else .35)
    model.dof_frictionloss[6:] = LEG_SCALE*(rng.uniform(.2, 1.2, 31) if case.drivetrain_noise else .7)
    # Rotating a compiled world plane leaves its static BVH at the original
    # orientation. Test geom pairs directly so high-side capsules are not culled.
    model.opt.disableflags |= mj.mjtDisableBit.mjDSBL_MIDPHASE
    torso = model.body("torso_link").id
    mass = model.body_mass[torso]
    model.body_mass[torso] += case.payload_kg
    model.body_inertia[torso] *= model.body_mass[torso]/mass
    model.body_ipos[torso] += case.torso_com_m
    floor = model.geom("sim_floor").id
    rotation = model.geom_quat[floor]
    mj.mju_euler2Quat(rotation, np.array([case.yaw, -radians(case.pitch_deg),
                                         radians(case.roll_deg)]), "zyx")
    model.geom_sameframe[floor] = mj.mjtSameFrame.mjSAMEFRAME_NONE
    model.geom_pos[floor, :2] = case.xy
    mj.mj_setConst(model, data)
    mj.mj_resetData(model, data)
    data.qpos[:2] = case.xy
    data.qpos[3:7] = rotation
    data.qpos[7:] = stance + jitter
    mj.mj_forward(model, data)
    feet = [model.geom(f"{s}_foot{i}_collision").id for s in "lr" for i in range(1, 8)]
    normal = data.geom_xmat[floor, 2::3]
    # Lower the free base to just touch at the lowest tilted capsule endpoint.
    height = ((data.geom_xpos[feet] - model.geom_pos[floor]) @ normal
              - abs(data.geom_xmat[feet, 2::3] @ normal)*model.geom_size[feet, 1]
              - model.geom_size[feet, 0])
    data.qpos[2] -= height.min()/normal[2]
    mj.mj_forward(model, data)


class Disturbances:
    def __init__(self, case, hz):
        self.hz = hz
        lo, hi = case.delay_ms
        if not (2 <= lo <= hi <= 12 and 0 <= case.motor_spread <= .15 and case.imu_hz in IMU_HZ):
            raise ValueError("delay, IMU rate or motor drift outside ELF3 envelope")
        self.lo, self.hi = round(lo*hz/1000), round(hi*hz/1000)
        if self.lo*1000 != lo*hz or self.hi*1000 != hi*hz:
            raise ValueError("delay bounds must fall on the physics clock")
        init, motors, self.sensor_rng, self.transport = [
            np.random.default_rng(s) for s in np.random.SeedSequence(case.seed).spawn(4)]
        self.total = int(self.transport.integers(self.lo, self.hi+1))
        self.jitter = init.uniform(-case.joint_jitter, case.joint_jitter, 31)
        self.jitter[-2:] = 0.
        self.shock_rng = np.random.default_rng([case.seed, 694])
        self.shock_scale = case.noise_scale
        self.shock = np.zeros(6)
        self.grounded = (True, True)
        self.last_impact = [-100, -100]
        self.gain, self.capacity = motors.uniform(1-case.motor_spread, 1+case.motor_spread, (2, 31))
        # Bias is constant for the episode. White noise is sampled on the sensor clock.
        # Channels: IMU rotation vector, gyro, specific force, q and dq.
        self.bias = init.uniform(-1, 1, 71)*case.noise_scale*np.repeat(
            [.008, .012, .08, .002, .005], [3, 3, 3, 31, 31])
        self.sigma = case.noise_scale*np.repeat([.0015, .006, .04, .0006, .008],
                                               [3, 3, 3, 31, 31])
        self.until = 0
        self.force = np.zeros(3)

    def impact(self, contact, tick):
        """Contact events perturb the IMU only. Damped 1 kHz alternating pulse."""
        self.shock *= -.69
        for foot, (now, before) in enumerate(zip(contact, self.grounded)):
            if now and not before and tick-self.last_impact[foot] >= 60:
                self.last_impact[foot] = tick
                pulse = self.shock_rng.uniform(-1., 1., 6)
                pulse[:3] *= .045
                pulse[3:] *= 1.25
                self.shock += self.shock_scale*pulse
        self.grounded = contact

    def delays(self):
        # Bounded jitter, changing by at most one tick to avoid reordering packets.
        self.total = min(self.hi, max(self.lo, self.total + int(self.transport.integers(-1, 2))))
        return (self.total+1)//2, self.total//2

    def noise(self):
        return self.bias + self.sensor_rng.standard_normal(71)*self.sigma

    def push(self, tick, quat, degrees, newtons, duration):
        if not (.1 <= duration <= .2 and 0 < newtons <= 100):
            raise ValueError("push must be in (0,100] N for 100-200 ms")
        angle = heading(quat) + radians(degrees)
        self.force[:] = newtons*cos(angle), newtons*sin(angle), 0.
        self.until = tick + round(duration*self.hz)

    def apply(self, data, pelvis, tick):
        data.xfrc_applied.fill(0.)
        if tick < self.until:
            data.xfrc_applied[pelvis, :3] = self.force
