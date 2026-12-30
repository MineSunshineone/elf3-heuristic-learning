# ELF3 Heuristic Learning

[中文](README.md) · [90-second video](media/elf3-90s.mp4) · [24 lines of gait math](docs/stride.py) · [Full controller](magic.py)

A 43.22 kg ELF3 walks in MuJoCo using pure Python. When it falls, we inspect the IMU and joint traces, change the equations and rerun the same seeds. No neural networks or gradient descent.

| [MuJoCo · 21.53 s](media/simulation.mp4) | [Hardware · 68.47 s](media/hardware.mp4) |
| :---: | :---: |
| [![ELF3 walking forward in MuJoCo](media/simulation.gif)](media/simulation.mp4) | [![ELF3 taking assisted steps with a spotter](media/hardware.gif)](media/hardware.mp4) |
| Forward, sideways, a turn and an 80 N push | A spotter helps out. We left the fall in. |

The hardware footage is from an earlier trial, muted and redacted. This revision has only been evaluated in simulation. Independent walking on hardware remains unverified.

## The magic trick

- [`f(t, v)`](docs/stride.py) turns time and forward speed into 31 joint targets in 24 lines. It illustrates a steady stride on level ground. [See the equations and knee angles](media/stride.png)
- [`magic.py`](magic.py) is the full single-file controller. It uses IMU and joint feedback to estimate center-of-mass velocity and foot loading, adjust foot placement and compute joint targets, PD gains and feedforward torques. [Read the source](policy/heuristic_walk.py)

**Simulation passes**　Basic flat 12/12 · Randomized flat 33/48 · Independent flat validation 27/48 · Mixed terrain 24/48. [Results and failure reasons](reports/scorecard.json)

<details>
<summary>Reproduce on Ubuntu 22.04 / WSLg</summary>

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m viewer.play_keyboard --gate-a
```

Omit `--gate-a` for keyboard control. Use `W/S` to walk forward or back, `A/D` to sidestep, `Q/E` to turn, Space to stop, `P` to push and `M` to cycle friction.

```bash
python -m pytest -q tests
python -m eval.gate_a --jobs 12
python -m eval.benchmark train --jobs 12 --traces none
```

The [fixed seeds](eval/splits.json) cover 48 Train, 48 Val and 120 frozen trials. The archived flat validation used 48 separate seeds. Formal Val and the frozen test remain unused.

The bundled model simplifies the visuals seen in the video and retains dynamics and collision geometry. Upper-body timing uses aggregate coefficients from [ELF3 AMP v4](https://github.com/JKYovo/Amp_mjlab/tree/0603ff5f04cbe57cd699cf113de833d04578fce3/src/assets/motions/elf3/amp_v4) clips A022 and A024.
</details>
