"""WSLg live ELF3. Run from the workspace with python3 -m viewer.play_keyboard."""
import argparse
import copy
from queue import Empty, SimpleQueue
from time import monotonic, sleep

import mujoco as mj
import mujoco.viewer
import numpy as np

from policy.heuristic_walk import COMMAND_LIMITS, CONTROL_HZ, IMU_HZ, clip
from sim.perturbations import Conditions
from viewer.terrain import draw_surface
from sim.env import Environment


class Controls:
    def __init__(self):
        self.cmd = [0., 0., 0.]
        self.auto = False
        self.angle = 0
        self.magnitude = 60
        self.friction_index = 2

    def key(self, code, env):
        key = chr(code).upper() if 0 <= code < 128 else ""
        motion = {"W": (0, .1), "S": (0, -.1), "A": (1, .1), "D": (1, -.1),
                  "Q": (2, .2), "E": (2, -.2)}
        if key in motion:
            i, change = motion[key]
            self.cmd[i] = round(clip(self.cmd[i] + change, *COMMAND_LIMITS[i]), 2)
        elif key == " ":
            self.cmd[:] = 0., 0., 0.
        elif key in ("1", "2", "3"):
            self.magnitude = 40 + 20*int(key)
        elif key in ("[", "]"):
            self.angle = (self.angle + (30 if key == "]" else -30)) % 360
        elif key == "P":
            env.push(self.angle, self.magnitude, .15)
        elif key == "M":
            values = (.45, .65, .8, 1., 1.15)
            self.friction_index = (self.friction_index+1) % len(values)
            env.friction(*([values[self.friction_index]]*2))


class Display:
    """The passive viewer receives only a separate MjModel and MjData."""
    def __init__(self, env, callback=None):
        self.model = copy.copy(env.model)
        self.model.geom_group[self.model.geom("sim_floor").id] = 5
        self.data = mj.MjData(self.model)
        self.data.qpos[:] = env.data.qpos
        mj.mj_forward(self.model, self.data)
        self.window = mujoco.viewer.launch_passive(self.model, self.data, key_callback=callback,
                                                 show_left_ui=False, show_right_ui=False)
        with self.window.lock():
            self.window.cam.distance = 2.55
            self.window.cam.azimuth = 122
            self.window.cam.elevation = -11
            self.window.opt.geomgroup[3] = self.window.opt.geomgroup[5] = 0
            self.window.opt.sitegroup[:] = 0

    def draw(self, env, controls=None, paused=False, *, overlay=None):
        window, d = self.window, self.data
        with window.lock():
            if overlay:
                window.cam.azimuth = 122 + np.degrees(env.case.yaw)
            d.time = env.data.time
            d.qpos[:] = env.data.qpos
            d.qvel[:] = env.data.qvel
            d.xfrc_applied.fill(0.)
            d.qfrc_applied.fill(0.)
            mj.mj_forward(self.model, d)
            window.cam.lookat[:] = (*d.qpos[:2], d.qpos[2]-.33 if overlay else .72)
            scene = window.user_scn
            scene.ngeom = 0
            surface = draw_surface(scene, env)
            force = env.data.xfrc_applied[env.pelvis, :3]
            if np.any(force):
                end = d.xpos[env.pelvis]
                arrow = mj.mjtGeom.mjGEOM_ARROW
                mj.mjv_initGeom(scene.geoms[scene.ngeom], arrow, np.zeros(3), np.zeros(3),
                                np.eye(3).ravel(), np.array([1., .27, .03, 1.], dtype=np.float32))
                mj.mjv_connector(scene.geoms[scene.ngeom], arrow, .02, end - force*.006, end)
                scene.ngeom += 1
        if overlay:
            window.set_texts([(mj.mjtFont.mjFONT_NORMAL, mj.mjtGridPos.mjGRID_TOPLEFT, *overlay),
                              (mj.mjtFont.mjFONT_NORMAL, mj.mjtGridPos.mjGRID_TOPRIGHT, *surface)])
            window.sync()
            return
        mode = "AUTO" if controls.auto else "KEYS"
        status = "FALL  /  R to reset" if paused else f"{mode}  /  {env.hz} Hz  |  IMU {env.case.imu_hz}"
        x, y, w = controls.cmd
        window.set_texts((mj.mjtFont.mjFONT_NORMAL, mj.mjtGridPos.mjGRID_TOPLEFT,
                          "ELF3   |   Phase 1\nW/S   A/D   Q/E\nSpace stop / G auto\nM   friction\n"
                          "1/2/3   force\n[ ]   direction\nP   push   /   R   reset",
                          f"{status}\n{x:+.1f}   {y:+.1f}   {w:+.1f}\n{d.time:.2f} s\n"
                          f"{env.mu[0]:.2f} / {env.mu[1]:.2f}\n{controls.magnitude} N\n"
                          f"{controls.angle} deg\n150 ms"))
        window.sync()


def watch_gate(hz):
    """Run the actual prerequisite in real time on a separate copy of the model."""
    from eval.gate_a import identity, measure
    tag = identity(hz)["policy_sha256"][:8]
    display = Display(Environment(hz=hz))
    window = display.window
    results = []
    start = last = 0.

    def draw(trial,env,log,cmd,result):
        nonlocal start,last
        if env.tick == 1:
            start, last = monotonic(), -1.
        if result is None and env.tick-last < hz/18:
            return True
        if not window.is_running():
            return False
        last = env.tick
        state = 'RUNNING'
        if result is not None:
            results.append(result)
            state = "PASS" if result["passed"] else "FAIL   "+", ".join(result["reasons"][:3])
        row = log.size-1
        load = log.rows["foot_force"][row]@log.normal
        R = log.rows["torso_R"][row]
        pitch = np.degrees(np.arcsin(np.clip(-R[2,0],-1.,1.)))
        axis = R[:2,0]/max(1e-8,np.linalg.norm(R[:2,0]))
        midpoint = log.rows["sole_xyz"][row,:,:2].mean(axis=0)
        ahead = (midpoint-log.rows["torso_xyz"][row,:2])@axis
        labels = ("ELF3  |  GATE A LIVE\nCase\nTime\nCmd x / y / yaw\nSole gap L / R\nLoad L / R\n"
                  "Pitch (+ forward)\nFeet vs torso\nPeak hip X error\nPeak ankle motor\nPassed\nStatus")
        values = (f"{tag}   /   {hz} Hz\n{trial.name}\n{env.data.time:.2f} s\n"
                  f"{cmd[0]:+.2f}   {cmd[1]:+.2f}   {cmd[2]:+.2f}\n"
                  f"{max(0,env.gap[0]*1000):.0f} / {max(0,env.gap[1]*1000):.0f} mm\n"
                  f"{load[0]:.0f} / {load[1]:.0f} N\n{pitch:+.1f} deg\n{100*ahead:+.1f} cm\n"
                  f"{np.degrees(env.hip_error):.1f} deg\n"
                  f"{env.pair_peak[:4].max()/32.:.1%}   (all phases)\n"
                  f"{sum(r['passed'] for r in results)} / {len(results)}\n{state}")
        display.draw(env,overlay=(labels,values))
        sleep(.8 if result is not None else max(0.,start+env.tick*env.dt-monotonic()))
        return True

    try:
        while window.is_running():
            results.clear()
            for index in [*range(1,12),0]:
                if measure((index,hz,{},None),draw) is None or not window.is_running():
                    return
    finally:
        window.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hz", type=int, choices=CONTROL_HZ, default=500)
    parser.add_argument("--demo", action="store_true", help="loop start, walk and stop live")
    parser.add_argument("--gate-a", action="store_true", help="live read-only flat Gate A cases")
    parser.add_argument("--imu-hz", type=int, choices=IMU_HZ, default=500)
    args = parser.parse_args()
    if args.gate_a:
        return watch_gate(args.hz)
    case = Conditions(imu_hz=args.imu_hz)
    env, controls = Environment(case, hz=args.hz), Controls()
    controls.auto = args.demo
    keys = SimpleQueue()
    display = Display(env, keys.put)
    paused = False
    next_tick = next_frame = monotonic()
    try:
        while display.window.is_running():
            try:
                while True:
                    key = keys.get_nowait()
                    if key in (ord("R"), ord("G")):
                        env, controls, paused = Environment(case, hz=args.hz), Controls(), False
                        controls.auto = key == ord("G")
                        next_tick = monotonic()
                    elif not paused:
                        if key in map(ord, "WSADQE "):
                            controls.auto = False
                        controls.key(key, env)
            except Empty:
                pass
            now = monotonic()
            if controls.auto and (env.tick >= round(7.8*env.hz) or (paused and now-next_tick > 1.)):
                env, controls, paused = Environment(case, hz=args.hz), Controls(), False
                controls.auto = True
                next_tick = now
            if not paused:
                # A slow render can delay wall time, never change dt or skip a PD step.
                for _ in range(20):
                    if next_tick > now:
                        break
                    if controls.auto:
                        controls.cmd[0] = .2 if .8 <= env.tick*env.dt < 4.8 else 0.
                    env.step(controls.cmd)
                    next_tick += env.dt
                    if env.data.qpos[2] < .78 or env.data.xmat[1, 8] < np.cos(np.deg2rad(30)):
                        paused = True
                        break
            if now >= next_frame:
                display.draw(env, controls, paused)
                next_frame = now + 1/50
            sleep(.001 if not paused else .01)
    finally:
        display.window.close()


if __name__ == "__main__":
    main()
