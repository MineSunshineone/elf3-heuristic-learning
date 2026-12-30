"""ELF3 outer loop. All angles in rad, quaternion wxyz, torso +x forward, +y left."""
from dataclasses import dataclass
from math import asin, atan2, cos, expm1, hypot, isfinite, pi, sin

from policy.kinematics import (G, I, MASS, OMEGA, ZERO, add, dot, inverse, local,
                               observe, rotate, scale, sub, world, yxz)

DEFAULT_HZ = 500
CONTROL_HZ = (500, 1000)
IMU_HZ = (200, 500)
JOINTS = tuple(axis + "_joint" for axis in (
    ["waist_y", "waist_x", "waist_z"]
    + [s + "_" + j for s in "lr" for j in
       ("hip_y", "hip_x", "hip_z", "knee_y", "ankle_y", "ankle_x")]
    + [s + "_" + j for s in "lr" for j in
       ("shoulder_y", "shoulder_x", "shoulder_z", "elbow_y", "wrist_x", "wrist_y", "wrist_z")]
    + ["head_z", "head_y"]))
# Checked against the installed MJCF at startup. Waist pitch has a tighter HW cap.
POSITION_LIMITS = (
    (.5236, .2618, 2.8798)
    + (2.8798, (-.48869, 3.0543), 2.8798, (-.087266, 2.618), (-.87266, .7854), .34907)
    + (2.8798, (-3.0543, .48869), 2.8798, (-.087266, 2.618), (-.87266, .7854), .34907)
    + (2.8798, (-.34907, 3.0543), 2.8798, (-.95993, 1.6581), 2.8798, 1.309, .7854)
    + (2.8798, (-3.0543, .34907), 2.8798, (-.95993, 1.6581), 2.8798, 1.309, .7854)
    + (1.57, .785))
POSITION_LIMITS = tuple(v if isinstance(v, tuple) else (-v, v) for v in POSITION_LIMITS)
# Joint-space limits. Serial thresholds from robot_hw.c, parallel joint limits
# from RobotHwMessageHandler.cpp. Motor-space limits are enforced separately.
TORQUE_LIMITS = ((90, 100, 150) + (150, 150, 45, 150, 50, 20)*2
                 + (45, 45, 21, 45, 21, 21, 21)*2 + (21, 21))
KP_MAX = ((180, 180, 260) + (260, 260, 80, 260, 60, 25)*2
          + (70, 70, 25, 70, 25, 25, 25)*2 + (25, 25))
KD_MAX = ((12, 12, 16) + (16, 16, 4.8, 16, 3.5, 2.)*2
          + (4.5, 4.5, 2., 4.5, 2., 2., 2.)*2 + (2., 2.))
KP = ((108.448, 162.672, 176.421) + (176.421, 176.421, 54.224, 176.421, 33.493, 15.)*2
      + (54.224, 54.224, 16.747, 54.224, 16.747, 16.747, 16.747)*2 + (16.747,)*2)
KD = ((6.904, 10.356, 11.231) + (11.231, 11.231, 3.452, 11.231, 2.132, 1.2)*2
      + (3.452, 3.452, 1.066, 3.452, 1.066, 1.066, 1.066)*2 + (1.066,)*2)
# Neutral arm pose and first harmonics from the two authorized ELF3 AMP clips.
STANCE = ((0.,)*3 + (-.20, -.02, .07, .44, -.24, .034)
          + (-.20, .02, -.07, .44, -.24, -.034)
          + (.106, .26, -.20, .99, .004, .082, .108)
          + (.106, -.26, .20, .99, -.004, .082, -.108) + (0., 0.))
# Nominal static joint torques in Nm, separate from the zero-offset handover pose.
_STATIC = ((.8, 0, 0) + (.39, 3.85, -.78, -10.77, 4.65, .30)
           + (.39, -3.85, .78, -10.77, 4.65, -.30)
           + (-.20, 2.4, .16, -1.27, 0, 0, 0)
           + (-.20, -2.4, -.16, -1.27, 0, 0, 0) + (0., 0.))
HOLD = STANCE
COMMAND_LIMITS = ((-.5, .8), (-.4, .4), (-1., 1.))


@dataclass(frozen=True, slots=True)
class Observation:
    quat: tuple
    gyro: tuple
    accel: tuple
    q: tuple
    dq: tuple
    q_ref: tuple
    error: tuple


def clip(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def heading(quat):
    w, x, y, z = quat
    return atan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))


# Nominal geometry and load are derived once from the same calibrated neutral pose.
HOME, COM, _, _ = observe(STANCE, (0.,)*31, I, ZERO)
WEIGHT = MASS*G
HALF_LOAD = WEIGHT/2


def baseline(leg):
    return leg.moments((COM[0],leg.foot[1],leg.foot[2]), (0.,0.,HALF_LOAD))


BIAS = tuple(baseline(leg) for leg in HOME)


@dataclass(slots=True)
class Gains:
    # Ramp and trajectory: m/s², rad/s², seconds, metres, radians.
    acceleration: float = .62
    braking: float = 0.6
    turn_accel: float = 1.4
    transition: float = .33
    period: float = 0.28
    cadence: float = 0.018
    width: float = 0.267
    lift: float = 0.05
    toe: float = 0.075
    stride_gain: float = 0.15
    level: float = .8  # fraction of the persistent hip height difference
    abduction: float = 1.12  # fraction of lateral reference damping
    turning: float = 0.118
    advance: float = .31
    # State estimation: seconds, metres and dimensionless fractions.
    fusion: float = .14
    rate_filter: float = .024
    contact_filter: float = .020
    contact_band: float = .025
    sensed_load: float = 0.26
    # Capture placement (fraction of ICP error), pressure (dimensionless, s).
    capture_x: float = .41
    capture_y: float = 0.63
    pressure: float = 1.55
    damping: float = .41
    bank: float = .66
    bank_rate: float = .23
    back_stride: float = 0.215   # s, reverse ankle excursion per m/s
    # Ground reaction, tracking and momentum: ratios, s, rad/(kg m²/s).
    back_advance: float = 0.61  # quadrature / in-phase displacement
    lean: float = 0.1         # s/m, desired forward trunk angle per m/s
    side_clearance: float = 0.123  # s, additional half width per m/s of side travel
    attitude: float = .22
    rate: float = .035
    drive: float = 0.61
    compliance: float = .28
    heading_gain: float = 1.6
    roll_lead: float = 0.8     # lateral correction in quadrature to hip swing
    hip_rate: float = 0.075    # s
    lateral_balance: float = .8  # rad/rad
    clearance: float = .012   # m stance shortening at speed
    cop_velocity: float = .15 # s when walking
    shift: float = 1.5         # fraction of LIPM sway
    place_yaw: float = 0.04    # s
    acceleration_cop: float = 0.026  # s²
    momentum: float = .055
    arm_drive: float = .018
    counterturn: float = 0.035


class HeuristicWalk(Gains):
    """Uses only the physical packet. Output is q_ref, kp, kd and separate tau_ff."""

    def __init__(self, **gains):
        super().__init__(**gains)
        self.reset()

    def reset(self):
        self.elapsed = self.blend = 0.
        self.phase = -pi/3
        self.speed = ZERO
        self.cruise = 0.
        self.velocity = ZERO
        self.bank_mean = self.side_speed = 0.
        self.swing_gap = [0.,0.]
        self.lift_trim = [0.,0.]
        self.swing_leg = None
        self.last = HOLD
        self.yaw_goal = None
        self.steering_bias = self.turn_rate = 0.
        self.balance = (0.,)*4
        self.weights = (.5,.5)
        self.grade = (0.,0.)
        self.ground = I
        self.ground_yaw = None
        self.slope_pitch = self.slope_roll = 0.
        self.recovery = self.exposed = self.cooldown = 0.
        self.risk = (0.,0.)
        self.rescues = 0
        self.load_scale = 1.
        self.capture = COM[:2]
        self.tau_ff = (0.,)*31

    def estimate(self, obs, dt):
        w,x,y,z = obs.quat
        r = atan2(2*(w*x+y*z),1-2*(x*x+y*y))
        p = asin(clip(2*(w*y-x*z), -1., 1.))
        body = yxz(I,p,r,0.)
        gyro = world(body,obs.gyro)
        acc = world(body,obs.accel)
        alpha = -expm1(-dt/self.rate_filter)
        self.balance = tuple(a+alpha*(b-a) for a,b in zip(self.balance,(r,p,*gyro[:2])))
        # Predict measured angles to the next control instant. Tracking residual
        # bounds the prediction with the known drive direction during lag.
        q = tuple(x+dt*v+clip(u-x,-abs(e),abs(e))*alpha
                  for x,v,u,e in zip(obs.q,obs.dq,obs.q_ref,obs.error))
        legs,com,vcom,momentum = observe(q,obs.dq,body,gyro)
        # Estimate the contact plane from two level soles and their baseline.
        # Carry its normal in heading coordinates through yaw changes. Angular
        # uncertainty is 0.008 rad IMU + six 0.002 rad encoder offsets.
        yaw = heading(obs.quat)
        if self.ground_yaw is None:
            self.ground_yaw = yaw
        angle = self.ground_yaw-yaw
        x,y = self.grade
        x,y = x*cos(angle)-y*sin(angle),y*cos(angle)+x*sin(angle)
        self.ground_yaw = yaw
        a,b = legs
        span = sub(a.foot,b.foot)
        # The persistent part of hip line tilt reveals uneven leg extension.
        self.bank_mean -= expm1(-dt/self.period)*(a.hip[2]-b.hip[2]-self.bank_mean)
        agreement = dot(a.frame[2],b.frame[2])
        resting = not self.blend and self.elapsed<self.fusion
        double = (min(self.weights)>.18 and agreement>.999 and
                  abs(dot(self.ground[2],sub(a.vfoot,b.vfoot)))<.08)
        if resting or double:
            normal = add(scale(a.frame[2],self.weights[0]),scale(b.frame[2],self.weights[1]))
            normal = sub(normal,scale(span,dot(span,normal)/max(.01,dot(span,span))))
            beta = -expm1(-dt/(self.contact_filter if resting else self.fusion))
            x += beta*(normal[0]-x)
            y += beta*(normal[1]-y)
        self.grade = x,y
        if hypot(x,y) > .008+6*.002:
            self.slope_pitch = asin(clip(x,-.12,.12))
            self.slope_roll = -asin(clip(y,-.12,.12))
            self.ground = yxz(I,self.slope_pitch,self.slope_roll,0.)
        else:
            self.slope_pitch = self.slope_roll = 0.
            self.ground = I
        n = self.ground[2]
        heights = [dot(n,leg.foot)-.11*abs(dot(n,leg.frame[0]))-.03*abs(dot(n,leg.frame[1]))
                   for leg in legs]
        self.gaps = heights[0]-heights[1],heights[1]-heights[0]
        low = [h+self.contact_filter*clip(dot(n,leg.vfoot),-.4,.4)
               for h,leg in zip(heights,legs)]
        measured = clip(.5 + (low[1]-low[0])/self.contact_band,0.,1.)
        scheduled = .5-.5*self.blend*clip(2.*sin(self.phase),-1.,1.)
        target = scheduled+self.sensed_load*(measured-scheduled)
        left = self.weights[0]-expm1(-dt/self.contact_filter)*(target-self.weights[0])
        self.weights = (left,1.-left)
        support_v = add(scale(legs[0].vfoot,left),scale(legs[1].vfoot,1.-left))
        vx,vy,vz = self.speed
        # Complementary filter, gravity and yaw removed. Bound touchdown spikes.
        predicted = (vx+dt*(clip(acc[0],-G,G)+gyro[2]*vy),
                     vy+dt*(clip(acc[1],-G,G)-gyro[2]*vx),vz+dt*clip(acc[2]-G,-G,G))
        self.speed = tuple(v-expm1(-dt/self.fusion)*(u-v)
                           for u,v in zip(sub(vcom,support_v),predicted))
        self.capture = tuple(com[k]+self.speed[k]/OMEGA for k in (0,1))
        return legs,com,momentum

    def step(self, obs: Observation, cmd, dt):
        if dt not in (.001,.002) or type(obs) is not Observation:
            raise ValueError("expected an ELF3 sensor packet and a 1 or 2 ms period")
        n = len(obs.q)
        if n not in (29,31) or any(len(a)!=size or not all(map(isfinite,a)) for a,size in
                zip((obs.q,obs.dq,obs.error,obs.q_ref,obs.quat,obs.gyro,obs.accel,cmd),
                    (n,n,n,n,4,3,3,3))) or abs(dot(obs.quat,obs.quat)+obs.quat[3]**2-1)>.01:
            raise ValueError("invalid sensor or command")
        self.elapsed += dt
        previous_v = self.velocity[0]
        # A diagonal change shares one tangential acceleration budget.
        dvx = clip(cmd[0],*COMMAND_LIMITS[0])-previous_v
        dvy = clip(cmd[1],*COMMAND_LIMITS[1])-self.velocity[1]
        both = bool(dvx and dvy)
        norm = hypot(dvx,dvy) if both else 1.
        ax = self.acceleration if cmd[0] else self.braking
        ay = self.acceleration
        if both:
            ax *= abs(dvx)/norm
            ay *= abs(dvy)/norm
        self.velocity = tuple(a+clip(clip(b,*limits)-a,-rate*dt,rate*dt)
                              for a,b,limits,rate in zip(self.velocity,cmd,COMMAND_LIMITS,
                              (ax,ay,self.turn_accel)))
        vx,vy,wz = self.velocity
        yaw = heading(obs.quat)
        if self.yaw_goal is None:
            self.yaw_goal = yaw
        self.yaw_goal += dt*wz
        # Heading corrects the distance lost on the inside of a moving turn.
        limit = OMEGA*self.width/2
        forward = clip(vx/limit,0.,1.)
        # Predict the heading at the next weight transfer. Average the
        # measured yaw rate over a step to reject alternating arm motion.
        self.turn_rate -= expm1(-dt/self.period)*(obs.gyro[2]-self.turn_rate)
        preview = (self.period/2)*(self.turn_rate-wz)*forward
        error = sin(self.yaw_goal-yaw-preview)
        # Integrate persistent heading error over complete steps, outside
        # normal toe-out. Forget the bias when changing direction or stopping.
        if vx>0. and not vy and not wz:
            excess = error-clip(error,-2*self.toe,2*self.toe)
            self.steering_bias = clip(self.steering_bias+dt*OMEGA*self.heading_gain*excess,-.4,.4)
        else:
            self.steering_bias *= 1.+expm1(-dt/self.period)
        # Leave toe-out available even during large heading errors. Only the
        # correction is limited, keeping the requested turn rate intact.
        yaw_room = self.toe/self.turning+abs(wz)
        steering = self.heading_gain*(1.+forward)*error+self.steering_bias
        turn = wz+steering+forward*(clip(steering,-yaw_room,yaw_room)-steering)
        amount = min(1.,hypot(vx,vy)+.35*abs(wz))
        # For a sidestep load the leading leg and swing the trailing leg
        # first. Mirroring the travel direction swaps the whole gait phase.
        if not self.blend and amount:
            # Start the preparatory transfer on the currently loaded side.
            right = vy>0. if vy else bool(vx and self.weights[1]>self.weights[0])
            self.phase = -pi/3 + (pi if right else 0.)
        # A persistent excursion of the capture point past the usable sole
        # margin requests one stride. Do not latch successive rescue cycles.
        self.cooldown = max(0.,self.cooldown-dt)
        self.recovery = max(0.,self.recovery-dt)
        if not amount and not self.blend and not self.cooldown:
            rx,ry = self.risk
            unsafe = rx<-.080 or rx>.105 or abs(ry)>.105
            self.exposed = self.exposed+dt if unsafe else 0.
            if self.exposed>=self.contact_filter:
                self.recovery = 2*self.period
                self.cooldown = self.recovery + 1./OMEGA
                self.phase = pi if ry<0. else 0.
                self.rescues += 1
                self.exposed = 0.
        else:
            self.exposed = 0.
        if self.recovery and not amount:
            self.blend = min(1.,self.blend+dt/self.hip_rate,self.recovery/self.hip_rate)
        else:
            self.blend = clip(self.blend + (dt if amount else -dt)/self.transition,0.,1.)
        b = self.blend
        # Separate momentum and drive. During braking the legs still need to
        # cycle and clear the floor until the measured mass has slowed down.
        self.cruise -= expm1(-dt/self.period)*(self.speed[0]-self.cruise)
        travel = clip(max(vx,self.cruise)/limit-1.,0.,1.)
        # The ankle cannot propel the torso fast enough for a long reaching
        # step if the integrated encoder/IMU speed is still far below target.
        reach = vx - travel*self.capture_x*max(0.,vx-max(0.,self.cruise)-limit/2)
        T = self.period-self.cadence*(amount+travel)
        frequency = pi/T
        self.phase = (self.phase+dt*frequency)%(2*pi) if b else -pi/3
        c,s = cos(self.phase),sin(self.phase)
        legs,com,hz = self.estimate(obs,dt)
        # Update clearance once per completed swing, never from a single
        # impact. Skip partial swings during startup and braking.
        if b<1.:
            self.swing_leg = None
            self.lift_trim = [0.,0.]
        else:
            airborne = int(s<0.)
            if airborne!=self.swing_leg:
                if self.swing_leg is None:
                    # The first swing is already under way at blend-in.
                    self.swing_gap[airborne]=self.clearance
                else:
                    j=self.swing_leg
                    deficit = max(0.,self.clearance-self.swing_gap[j])
                    self.lift_trim[j] += self.compliance*(deficit-self.lift_trim[j])
                    self.swing_gap[airborne]=0.
                self.swing_leg=airborne
            self.swing_gap[airborne]=max(self.swing_gap[airborne],self.gaps[airborne])
        roll,pitch,wx,wy = self.balance
        roll += atan2(vx*wz,G)
        q,ff,kp,kd = list(HOLD),list(_STATIC),list(KP),list(KD)
        # Measured upper-limb yaw momentum plus the two retargeted harmonics.
        incline = clip(self.lean*vx,0.,.12)
        q[0] = self.attitude*(pitch-incline)+self.rate*wy-incline
        q[1] = self.attitude*roll+self.rate*wx
        # On blended commands avoid an abrupt arm reversal at vx=0.
        back = max(0.,-vx)/max(1.e-9,abs(vx)+hypot(vy,wz*self.width/2))
        # Rotate the phase, not the amplitude. Reversing on a diagonal
        # should never make both arms stop at the midpoint of the turn.
        if 0.<back<1.:
            arm_c,arm_s = cos(self.phase+pi*back),sin(self.phase+pi*back)
        else:
            arm_c,arm_s = (-c,-s) if back else (c,s)
        q[2] = amount*.28*(.1817*arm_c+.0302*arm_s) + self.counterturn*(1.+forward)*vx*s + self.momentum*hz
        for sign,arm in ((1,15),(-1,22)):
            q[arm] += sign*(amount*(-.1263*arm_c+.0433*arm_s)-self.arm_drive*vx*c)
            q[arm+3] += sign*amount*(-.0997*arm_c+.0142*arm_s)

        # First Fourier component of alternating LIPM support, in m.
        sway = 2*self.width/pi * OMEGA**2/(OMEGA**2+frequency**2)
        # Widen the lateral support polygon by the planned side excursion.
        # Normalise ICP feedback so it does not cancel the commanded step.
        capture_y = self.capture_y*(1.+travel/2)*self.width/(self.width+2*T*abs(vy))
        # Aim one support interval ahead on a curve. The tangent rotates
        # during the step, introducing a body-frame lateral velocity.
        tangent = vy+vx*sin(wz*T/2)
        # Estimate side slip over a step, not at a single impact. Forward
        # motion consumes part of the available lateral swing velocity.
        self.side_speed -= expm1(-dt/T)*(self.speed[1]-self.side_speed)
        side_drive = tangent + forward*abs(vy)*clip((vy-self.side_speed)*OMEGA*T/(2*COMMAND_LIMITS[1][1]),-1.,1.)
        expected = vx, tangent-b*frequency*sway*c
        delta = tuple(self.capture[k]-com[k]-expected[k]/OMEGA for k in (0,1))
        # Desired pressure centre relative to the support polygon centre.
        centre = scale(add(legs[0].ankle,legs[1].ankle),.5)
        dx = com[0]-centre[0] - (COM[0]-HOME[0].ankle[0])
        dy = com[1]-centre[1]
        self.risk = dx+self.speed[0]/OMEGA,dy+self.speed[1]/OMEGA
        gain = (1.-b)*self.damping + b*self.cop_velocity
        pressure_x = clip(self.pressure*dx + gain*delta[0]*OMEGA -
                          self.acceleration_cop*(vx-previous_v)/dt, -.072,.096)
        # Share centripetal demand with the velocity loop over one LIPM time.
        residual = vx*wz/OMEGA**2*(1.-OMEGA*self.bank_rate)
        pressure_y = clip(self.bank*(dy+b*sway*s)+self.bank_rate*(self.speed[1]-expected[1])
                          -residual,-.022,.022)
        pelvis = yxz(I,q[0]+incline,q[1],q[2])
        loads = self.weights
        grade = self.ground is not I
        if not b and (grade or abs(self.risk[1])>.03):
            # Allocate the excess lateral CoP demand through the legs.
            shift = self.pressure*dy+self.damping*self.speed[1]-pressure_y
            left = clip(.5+shift/max(.12,legs[0].foot[1]-legs[1].foot[1]),.04,.96)
            loads = left,1.-left
        if not b and self.elapsed>self.fusion and hypot(*self.speed[:2])<.08:
            # Opposing static knee tracking torque is a payload residual.
            deficit = sum(KP[i]*obs.error[i]-KD[i]*obs.dq[i] for i in (6,12))
            if abs(deficit)>2.4:
                self.load_scale = clip(self.load_scale-dt*deficit/(WEIGHT*.08),.91,1.09)
        centre_x = sum(w*leg.ankle[0] for w,leg in zip(loads,legs))
        centre_y = sum(w*leg.foot[1] for w,leg in zip(loads,legs))
        base_x = COM[0]-HOME[0].ankle[0]
        # One net reaction line through the centre of mass. Separate reaction
        # lines to each foot would produce large opposing forces in quiet stance.
        height = max(.4,com[2]-centre[2]+.04)
        reaction = ((com[0]-centre_x-base_x-pressure_x)/height,
                    (com[1]-centre_y-pressure_y)/height,1.)
        stride = self.stride_gain+back*(self.back_stride-self.stride_gain)
        lead = self.advance+back*(self.back_advance-self.advance)
        # Advance swing by at most the load filter lag as a lateral step
        # consumes the support margin, or torso lean passes a sole half-length.
        lateral_use = abs(vy)*T/(self.width/2)
        overhang = max(0.,height*abs(sin(pitch))-.11) if pitch*vx>0. else 0.
        lead += frequency*self.contact_filter*min(1.,lateral_use+overhang/self.contact_band)
        # Derive stride from the current step duration. At high cadence a
        # fixed amplitude would put the heel ahead of the capture point.
        travel_x = stride*reach*(1.-self.cadence*2*travel/self.period)
        lift = self.lift+self.clearance*travel
        distance = hypot(vx,vy)*T
        unload = min(1.,distance/self.lift)
        for j,(sign,i) in enumerate(((1,3),(-1,9))):
            leg = legs[j]
            swing,fore = sign*s,sign*c
            air = max(0.,swing)**2
            progress = clip((1.-fore)*.5+.25*swing,0.,1.)
            # Place the ankle relative to the moving COM, then solve all six axes.
            path = -fore+lead*swing
            lateral_path = -fore+self.advance*swing
            curve_x = self.stride_gain*turn*sign*self.width/2
            x = HOME[j].ankle[0]+travel_x*path-curve_x*lateral_path
            x += b*progress*self.capture_x*clip(delta[0]+dx,-.20,.20)
            half = self.width/2 + self.side_clearance*abs(vy)+travel*self.clearance
            y = sign*half+b*self.shift*sway*s+self.stride_gain*side_drive*lateral_path
            y += b*progress*capture_y*clip(delta[1]+dy+b*sway*s,-.14,.14)
            if swing>0.:
                other = legs[1-j].ankle[1]
                limit_y = .18 if grade or self.recovery or abs(self.risk[1])>self.width/2 else .12
                y = other+sign*max(limit_y,sign*(y-other))
            hip_drop = legs[1-j].hip[2]-leg.hip[2]
            clearance = lift+unload*self.lift_trim[j]+travel*clip(hip_drop,-.5*lift,.5*lift)
            normal = self.ground[2]
            ground_z = -(normal[0]*(x-HOME[j].ankle[0])+normal[1]*y)/normal[2]
            # Extend the higher support leg to lift the low swing side.
            # Do not suppress the actual terrain height difference.
            bias = self.bank_mean-clip(self.bank_mean,-.006,.006)
            level = -sign*self.level*bias*max(0.,-swing)*unload
            z = HOME[j].ankle[2]+clearance*air+self.clearance*b+ground_z+level
            target = local(pelvis,sub((x,y,z),HOME[j].hip))
            orientation = rotate(self.ground,2,sign*self.toe+self.turning*turn*lateral_path+self.place_yaw*turn*swing)
            joint = inverse(target, tuple(local(pelvis,a) for a in orientation))
            for k in range(6):
                q[i+k] += b*(joint[k]-HOLD[i+k])
            # Put the incoming leg under the observed trunk lean. The
            # outgoing leg produces the opposite reaction on the pelvis.
            q[i] += b*fore*(pitch-incline+self.hip_rate*wy)
            # Feed the lateral correction before touchdown. Compensate the
            # phase lag of hip abduction when moving forward.
            lead_y = self.roll_lead*forward
            q[i+1] += b*(fore-lead_y*swing)*(self.lateral_balance*roll+self.hip_rate*wx)
            # Dynamic IK feedforward. Compensate damping only for reference
            # velocity, not the measured tracking error or the feedback terms.
            horiz = frequency*(swing+lead*fore)
            rate_z = clearance*2*frequency*max(0.,swing)*fore
            dk = rate_z/(.32*max(.15,sin(.5*joint[3])))
            lateral_rate = frequency*(swing+self.advance*fore)
            dh = -.5*dk-(travel_x*horiz-curve_x*lateral_rate)/.62
            # Measured sole orientation feedback in flight, yielding on landing.
            q[i+4] += b*air*atan2(dot(normal,leg.frame[0]),dot(normal,leg.frame[2]))
            q[i+5] -= b*air*atan2(dot(normal,leg.frame[1]),dot(normal,leg.frame[2]))
            if grade:
                # A shorter uphill leg levels the pelvis before takeoff.
                flex = 2.*(1.-b)*ground_z/(.64*sin(HOLD[i+3]/2))
                q[i] -= flex/2
                q[i+3] += flex
                q[i+4] += (1.-b)*self.slope_pitch-flex/2
                q[i+5] += (1.-b)*self.slope_roll
            for k in (3,4,5):
                kp[i+k] *= 1.-self.compliance*b*air
                kd[i+k] = min(KD_MAX[i+k],kd[i+k]*(1+self.compliance*b*max(0.,-fore)))
            point = (leg.ankle[0]+base_x+pressure_x,
                     leg.foot[1]+pressure_y,leg.foot[2])
            force = scale(reaction, WEIGHT*self.load_scale*loads[j])
            moments = leg.moments(point,force)
            for k in range(6):
                effort = moments[k]-BIAS[j][k]
                ff[i+k] += effort
            # The hip follows the reference velocity during stance and swing.
            ff[i] += self.drive*kd[i]*dh*b
            ff[i+1] += self.abduction*kd[i+1]*b*self.stride_gain*side_drive*lateral_rate/.62
            ff[i+3] += self.drive*kd[i+3]*dk*b
            ff[i+4] -= self.drive*kd[i+4]*(dh+dk)*b
            ff[i+4] = clip(ff[i+4],-26.,26.)
            ff[i+5] = clip(ff[i+5],-8.,8.)
        ramp = min(1., self.elapsed/.08)
        ramp *= ramp*(3.-2.*ramp)
        for i in range(29):
            step = (16. if i<15 else 9.)*dt
            q[i] = clip(clip(q[i],*POSITION_LIMITS[i]),self.last[i]-step,self.last[i]+step)
            if ramp < 1.:
                q[i] = obs.q[i]+ramp*(q[i]-obs.q[i])
        self.last = tuple(q)
        self.tau_ff = tuple(ramp*clip(t,-limit,limit) for t,limit in zip(ff[:n],TORQUE_LIMITS))
        return self.last[:n],tuple(kp[:n]),tuple(kd[:n])
