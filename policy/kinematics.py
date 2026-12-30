"""ELF3 rigid-body geometry. Metres, kg, radians. Frames are tuples of columns."""
from math import acos, asin, atan2, cos, sin, sqrt

I = ((1.,0.,0.), (0.,1.,0.), (0.,0.,1.))
ZERO = (0.,0.,0.)
L = .32
HIP_Y = .136
MASS = 43.22247589
G = 9.81
OMEGA = 3.674
SOLE = (.03, 0., -.04)


def add(a,b):
    return a[0]+b[0], a[1]+b[1], a[2]+b[2]


def sub(a,b):
    return a[0]-b[0], a[1]-b[1], a[2]-b[2]


def scale(a,k):
    return a[0]*k, a[1]*k, a[2]*k


def dot(a,b):
    return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]


def cross(a,b):
    return a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]


def world(R, p):
    (a,b,c),(d,e,f),(g,h,i) = R
    x,y,z = p
    return a*x+d*y+g*z, b*x+e*y+h*z, c*x+f*y+i*z


def local(R,p):
    return dot(R[0],p), dot(R[1],p), dot(R[2],p)


def rotate(R, axis, angle):
    a,b,c = R
    u,v = cos(angle), sin(angle)
    if axis == 0:
        return a, add(scale(b,u), scale(c,v)), sub(scale(c,u), scale(b,v))
    if axis == 1:
        return sub(scale(a,u), scale(c,v)), b, add(scale(c,u), scale(a,v))
    return add(scale(a,u),scale(b,v)), sub(scale(b,u),scale(a,v)), c


def yxz(R, p, r, y):
    return rotate(rotate(rotate(R,1,p),0,r),2,y)


def angles(R):
    return atan2(R[2][0], R[2][2]), -asin(max(-1.,min(1.,R[2][1]))), atan2(R[0][1], R[1][1])


def inverse(displacement, foot):
    """Closed form for Y-X-Z hip, Y knee and Y-X ankle, in the pelvis frame."""
    x,y,z = local(foot, scale(displacement,-1.))
    radius = max(.001, sqrt(x*x+y*y+z*z))
    knee = 2.*acos(min(1.,radius/(2*L)))
    bank = atan2(y,z)
    ankle = -atan2(x,sqrt(y*y+z*z)) - knee*.5
    hip = rotate(rotate(foot,0,-bank),1,-ankle-knee)
    return (*angles(hip), knee, ankle, bank)


def advance(p, v, w, offset):
    """Rigid-body Jacobian times velocity, evaluated recursively."""
    return add(p,offset), add(v,cross(w,offset))


def joint(R, w, axis, angle, speed):
    return rotate(R,axis,angle), add(w,scale(R[axis],speed))


class Leg:
    __slots__ = ("hip","knee","ankle","foot","vfoot","axes","frame","lowest",
                 "thigh","shank","ball","com_sum","vel_sum","yaw")

    def __init__(self, q, dq, i, sign, root):
        p, v, R, w = root
        self.hip, vh = advance(p,v,w,world(R,(0.,sign*HIP_Y,-.156)))
        ay = R[1]
        R,w = joint(R,w,1,q[i],dq[i])
        ax = R[0]
        R,w = joint(R,w,0,q[i+1],dq[i+1])
        az = R[2]
        R,w = joint(R,w,2,q[i+2],dq[i+2])
        self.knee, vk = advance(self.hip, vh, w, scale(R[2],-L))
        self.thigh, vt = advance(self.hip,vh,w,world(R,(-.006,-sign*.007,-.140)))
        ky = R[1]
        R,w = joint(R,w,1,q[i+3],dq[i+3])
        self.shank, vs = advance(self.knee,vk,w,world(R,(.00668,sign*.00375,-.1445)))
        self.ankle, va = advance(self.knee,vk,w,scale(R[2],-L))
        R,w = joint(R,w,1,q[i+4],dq[i+4])
        self.axes = ay,ax,az,ky,ky,R[0]
        R,w = joint(R,w,0,q[i+5],dq[i+5])
        self.frame = R
        self.foot,self.vfoot = advance(self.ankle,va,w,world(R,SOLE))
        self.ball, vb = advance(self.ankle,va,w,world(R,(.0203,0.,-.0236)))
        self.lowest = self.foot[2] - .11*abs(R[0][2]) - .03*abs(R[1][2])
        self.yaw = atan2(R[0][1],R[0][0])
        self.com_sum = add(add(scale(self.thigh,4.922),scale(self.shank,1.87)),scale(self.ball,.3925))
        self.vel_sum = add(add(scale(vt,4.922),scale(vs,1.87)),scale(vb,.3925))

    def moments(self, point, force):
        """Gravity bias minus J^T F, using ground reaction on the robot."""
        weight = (0.,0.,G)
        distal = sub(cross(sub(self.ball,self.ankle),scale(weight,.3925)),
                     cross(sub(point,self.ankle),force))
        mid = add(distal, add(cross(sub(self.ankle,self.knee),sub(scale(weight,.3925),force)),
                              cross(sub(self.shank,self.knee),scale(weight,1.87))))
        root = add(mid,add(cross(sub(self.knee,self.hip),sub(scale(weight,2.2625),force)),
                           cross(sub(self.thigh,self.hip),scale(weight,4.922))))
        a,b,c,d,e,f = self.axes
        return dot(a,root),dot(b,root),dot(c,root),dot(d,mid),dot(e,distal),dot(f,distal)


def arm(q,dq,i,sign,R,gyro):
    """Arm first moments and yaw momentum about the torso (kg m^2/s)."""
    p = world(R,(0.,sign*.178,.087))
    v,w = cross(gyro,p),gyro
    R,w = joint(R,w,1,q[i],dq[i])
    R,w = joint(R,w,0,q[i+1],dq[i+1])
    R,w = joint(R,w,2,q[i+2],dq[i+2])
    upper, vu = advance(p,v,w,world(R,(-.008,-sign*.004,-.113)))
    p,v = advance(p,v,w,scale(R[2],-.256))
    R,w = joint(R,w,1,q[i+3],dq[i+3])
    lower, vl = advance(p,v,w,world(R,(.123,sign*.002,0.)))
    p,v = advance(p,v,w,scale(R[0],.256))
    R,w = joint(R,w,0,q[i+4],dq[i+4])
    R,w = joint(R,w,1,q[i+5],dq[i+5])
    R,w = joint(R,w,2,q[i+6],dq[i+6])
    hand, vh = advance(p,v,w,world(R,(.0045,0.,.001)))
    mp = add(add(scale(upper,2.81),scale(lower,1.352)),scale(hand,.668))
    mv = add(add(scale(vu,2.81),scale(vl,1.352)),scale(vh,.668))
    hz = (2.81*cross(upper,vu)[2]+1.352*cross(lower,vl)[2]+.668*cross(hand,vh)[2]
          + .00022*dot(R[2],w)*R[2][2])
    return mp,mv,hz


def observe(q,dq,body,gyro):
    """Kinematic estimate in the level torso-heading frame. No simulator state."""
    pelvis = scale(body[2],-.2265)
    vp = cross(gyro,pelvis)
    R,w = joint(body,gyro,1,q[0],dq[0])
    R,w = joint(R,w,0,q[1],dq[1])
    R,w = joint(R,w,2,q[2],dq[2])
    root = pelvis,vp,R,w
    legs = Leg(q,dq,3,1,root),Leg(q,dq,9,-1,root)
    # Torso plus head, and the pelvis group at their mass-weighted offsets.
    head = world(body,(.003,0.,.021))
    hip, vh = advance(pelvis,vp,w,scale(R[2],-.1205))
    mp = add(scale(head,13.615),scale(hip,5.579))
    mv = add(scale(cross(gyro,head),13.615),scale(vh,5.579))
    momentum = 0.
    for j,sign,leg in ((15,1,legs[0]), (22,-1,legs[1])):
        p,v,h = arm(q,dq,j,sign,body,gyro)
        mp = add(mp,add(p,leg.com_sum))
        mv = add(mv,add(v,leg.vel_sum))
        momentum += h
    return legs,scale(mp,1/MASS),scale(mv,1/MASS),momentum
