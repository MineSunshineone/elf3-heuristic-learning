"""Draw the measured MuJoCo plane in the dynamic scene, never in the physics model."""
import mujoco as mj
import numpy as np

BOX = mj.mjtGeom.mjGEOM_BOX
DOT = mj.mjtGeom.mjGEOM_SPHERE
BAR = mj.mjtGeom.mjGEOM_CAPSULE
IDENTITY = np.eye(3)
TEAL = (.06, .76, .76, 1.)
AMBER = (1., .65, .14, 1.)
GREEN = (.18, 1., .46, 1.)


def add(scene, kind, pos, size, color, rotation=IDENTITY):
    geom = scene.geoms[scene.ngeom]
    mj.mjv_initGeom(geom, kind, np.asarray(size, dtype=float), np.asarray(pos, dtype=float),
                    rotation.ravel(), np.asarray(color, dtype=np.float32))
    scene.ngeom += 1
    return geom


def line(scene, a, b, color, radius=.006):
    g = add(scene, BAR, a, (.001, .001, .001), color)
    mj.mjv_connector(g, BAR, radius, a, b)


def draw_surface(scene, env):
    d, m = env.data, env.model
    floor = m.geom("sim_floor").id
    origin = d.geom_xpos[floor]
    R = d.geom_xmat[floor].reshape(3, 3)
    forward, left, up = R.T
    # Tile axes come from the actual contact plane. The top face is exactly at z_local=0.
    centre = origin + 3*forward
    add(scene, BOX, centre-.065*up, (8., 4., .065), (.15, .21, .27, 1), R)
    for i in range(-15, 16):
        add(scene, BOX, centre+.5*i*forward, (.0017, 4., .00015), (.28, .36, .42, 1), R)
    for j in range(-7, 8):
        add(scene, BOX, centre+.5*j*left, (8., .0017, .00015), (.28, .36, .42, 1), R)
    for j in (-1, 1):
        add(scene, BOX, centre+j*.75*left, (8., .008, .0003), TEAL, R)
    # A 2 m spirit level on the far side, parallel to the steepest gradient.
    grade = up[:2]
    steep = np.linalg.norm(grade)
    axis = np.r_[-grade/max(steep, 1e-8), 0.] if steep > 1e-5 else np.r_[forward[:2], 0.]
    tangent = axis + np.array([0., 0., steep/up[2]])
    # Put the ruler behind the robot, even on pure cross slopes.
    pivot = d.qpos[:3] - up*((d.qpos[:3]-origin)@up)
    pivot = pivot + 1.4*left - .85*forward + np.array([0., 0., .19])
    line(scene, pivot-axis, pivot+axis, AMBER, .009)
    line(scene, pivot-tangent, pivot+tangent, TEAL, .009)
    for sign in (-1, 1):
        end = pivot+sign*tangent
        line(scene, end, end-[0., 0., .19], (.56, .65, .72, 1), .004)

    # World-level platform under the slope makes even a small tilt visible.
    add(scene, BOX, (0., 0., -2.05), (35., 35., .05), (.085, .105, .13, 1.))
    depths = []
    for c in d.contact:
        if floor not in c.geom:
            continue
        name = m.geom(int(sum(c.geom)-floor)).name
        if "_foot" in name:
            depths.append(max(0., -c.dist*1000))
            add(scene, DOT, c.pos+.004*up, (.007, .007, .007), GREEN)
    angle = np.degrees(np.arccos(np.clip(up[2], -1., 1.)))
    labels = "SLOPE\nAmber\nTeal\nGreen\nSole depth"
    values = (f"{angle:.2f} deg\nWorld level\nGround grade\n{len(depths)} contacts\n"
              f"{max(depths, default=0.):.2f} mm")
    return labels, values
