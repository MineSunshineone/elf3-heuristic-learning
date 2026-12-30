# ELF3 启发式学习

[English](README.en.md) · [90 秒无字视频](media/elf3-90s.mp4) · [24 行步态公式](docs/stride.py) · [完整策略](magic.py)

用纯 Python 让 43.22 kg 的 ELF3 在 MuJoCo 里走路。摔了就回看 IMU 和关节数据，改公式，用同一组种子再跑。没有神经网络，也没有梯度下降。

| [MuJoCo · 21.53 秒](media/simulation.mp4) | [实机 · 68.47 秒](media/hardware.mp4) |
| :---: | :---: |
| [![ELF3 在 MuJoCo 中直行](media/simulation.gif)](media/simulation.mp4) | [![保护人员扶着 ELF3 行走](media/hardware.gif)](media/hardware.mp4) |
| 直行、横移、弧线、80 N 受推 | 有人扶，最后那一跤也留着了 |

实机视频来自早期试验，已静音、打码。当前策略只在仿真中评测，尚未验证真机独立行走。

## 魔法代码

- [`f(t, v)`](docs/stride.py) 用 24 行把时间和前进速度变成 31 个关节目标角，只演示平地匀速步态。[看公式和膝关节曲线](media/stride.png)
- [`magic.py`](magic.py) 是完整的单文件控制器。它用 IMU 和关节反馈估计重心速度与双脚承重，修正落脚点，再算出关节目标、PD 增益和前馈力矩。[读原版代码](policy/heuristic_walk.py)

**仿真通过数**　平地基础 12/12 · 平地随机 33/48 · 独立平地验证 27/48 · 含坡度扰动 24/48。[逐场成绩与失败原因](reports/scorecard.json)

<details>
<summary>在 Ubuntu 22.04 / WSLg 上复现</summary>

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m viewer.play_keyboard --gate-a
```

去掉 `--gate-a` 可手动控制。`W/S` 前后，`A/D` 横移，`Q/E` 转向，空格停步，`P` 施加推力，`M` 切换摩擦。

```bash
python -m pytest -q tests
python -m eval.gate_a --jobs 12
python -m eval.benchmark train --jobs 12 --traces none
```

[固定种子](eval/splits.json) 包含 Train 48、Val 48 和冻结测试 120。上面的独立平地验证来自另外 48 个种子的历史记录。正式 Val 和冻结测试均未运行。

视频使用完整外观，仓库模型简化了外观，保留动力学和碰撞几何。上身节律取自 [ELF3 AMP v4](https://github.com/JKYovo/Amp_mjlab/tree/0603ff5f04cbe57cd699cf113de833d04578fce3/src/assets/motions/elf3/amp_v4) A022、A024 的汇总系数。
</details>
