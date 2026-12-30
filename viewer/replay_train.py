"""Read-only replay of finished, versioned 500 Hz Train telemetry."""
import json
from time import monotonic,sleep
from queue import SimpleQueue
import mujoco as mj
import numpy as np
from eval.benchmark import ROOT
from viewer.play_keyboard import Display
from sim.env import Environment
from sim.perturbations import Conditions


def latest():
    suite = json.loads((ROOT/"exports/suite.json").read_text())["suite_sha256"]
    for path in sorted((ROOT/"logs").glob("train_500Hz_*/scorecard.json"),reverse=True):
        try:
            card = json.loads(path.read_text())
        except json.JSONDecodeError:
            continue
        if (card["split"]=="train" and card["suite_sha256"]==suite and card["traces"]=="all"
                and all((path.parent/c["trace"]).is_file() for c in card["cases"])):
            return path.parent, card
    raise FileNotFoundError("no complete Train telemetry for the locked suite")


def main():
    keys = SimpleQueue()
    view = Display(Environment(),keys.put)
    index = 33
    previous = None
    try:
        while view.window.is_running():
            root,report = latest()
            if previous and previous != root:
                index = 0
            previous = root
            row = report["cases"][index]
            c = Conditions(**row["conditions"])
            env = Environment(c)
            d = env.data
            with np.load(root/row["trace"],allow_pickle=False) as trace:
                a = {k:trace[k] for k in ("q","torso_xyz","torso_R","cmd","push","foot_force","time")}
            n = len(a["q"])
            start = monotonic()
            paused = False
            i = 0
            while view.window.is_running():
                skip = False
                while not keys.empty():
                    key = keys.get()
                    if key == 32:
                        paused = not paused
                        start = monotonic()-i*.002
                    elif key == ord("N"):
                        skip = True
                if skip:
                    break
                if not paused:
                    i = min(n-1,round((monotonic()-start)*500))
                d.time = a["time"][i]
                d.qpos[:3] = a["torso_xyz"][i]
                mj.mju_mat2Quat(d.qpos[3:7],a["torso_R"][i].ravel())
                d.qpos[7:] = a["q"][i]
                d.xfrc_applied[env.pelvis,:3] = a["push"][i]
                mj.mj_forward(env.model,d)
                pitch = np.degrees(np.arcsin(-a["torso_R"][i,2,0]))
                load = a["foot_force"][i]@d.geom_xmat[env.floor,2::3]
                status = "PAUSED" if paused else "REPLAY"
                if i==n-1:
                    status = "PASS" if row["passed"] else "FAIL   "+", ".join(row["reasons"][:3])
                labels = ("ELF3   |   TRAIN REPLAY\nRun / score\nTrial\nTime\nCmd x y yaw\n"
                          "Slope pitch / roll\nFriction L / R\nPayload / IMU\nPush\nFoot load L / R\n"
                          "Trunk pitch\nSpace pause   N next")
                values = (f"{report['policy_sha256'][:8]}   /   recorded 500 Hz\n"
                          f"{report['gate']}    {report['summary']['total']['passed']}/48\n"
                          f"{index+1}/48   {row['name']}\n{d.time:.2f} / {n*.002:.2f} s\n"
                          + " ".join(f"{x:+.2f}" for x in a["cmd"][i])+"\n"
                          f"{c.pitch_deg:+.1f} / {c.roll_deg:+.1f} deg\n{c.mu_left:.2f} / {c.mu_right:.2f}\n"
                          f"{c.payload_kg:+.1f} kg / {c.imu_hz} Hz\n{np.linalg.norm(a['push'][i]):.0f} N "
                          f"({row['force_n']} N at {row['push_at_s']:.2f}s)\n"
                          f"{load[0]:.0f} / {load[1]:.0f} N\n{pitch:+.1f} deg\n{status}")
                view.draw(env,overlay=(labels,values))
                if i==n-1:
                    sleep(.85)
                    break
                sleep(.032)
            index = (index+1)%len(report["cases"])
    finally:
        view.window.close()


if __name__ == "__main__":
    main()
