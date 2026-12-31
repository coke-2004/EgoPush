# EgoPush · 用局部机载视觉摆放 NYU

MuJoCo 中的 RBY1 轮式双臂机器人从随机位置出发，寻找 20 个散放的橙色方箱，再逐个搬成 NYU。控制器读取机载 RGB-D、相机关节角和底盘瞬时角速度。箱群记忆、搬运次序和行驶方向都在运行时计算。

## 运行一次

使用 Python 3.11，在 Linux 上准备 EGL / OpenGL 驱动。录像另需 ffmpeg 和 Noto Sans CJK 字体。

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.lock.txt
MUJOCO_GL=egl .venv/bin/python -m arrangement runs/demo 10001
.venv/bin/python -m arrangement.render runs/demo/seed_10001 demo.mp4
```

已有本地工作区可直接使用 `.conda/bin/python`。一次运行会创建独立种子目录，其中 config.json 保存机器人和槽位，result.json 保存逐箱评分及停止原因，trace.npz 保存仿真回放。重复同一种子时使用新的输出目录。

## 从哪里读代码

| 想做什么 | 入口 |
|---|---|
| 观察箱子、估计箱边朝向 | [RGB-D 识别](arrangement/perception.py) |
| 看机器人如何给箱子编号、匹配和重新抓放 | [控制流程](arrangement/controller.py) |
| 决定先搬哪箱、分配哪个槽位 | [搬运规划](arrangement/planning.py) |
| 根据障碍和持箱状态选择行驶路线 | [局部路径规划](arrangement/route.py) |
| 更换本体、标定相机或抓取动作 | [RBY1 适配器](arrangement/robot.py) 和 [扩展说明](docs/extension.md) |
| 更改目标字形 | [米制槽位模板](arrangement/shapes/nyu.json) |
| 查看物理终态如何评分 | [评分代码](arrangement/metrics.py) |
| 查看 20 个新种子的结果和代表视频 | [HTML 架构与实验报告](experiments/nyu-9800/REPORT.html) · [逐场结果](experiments/nyu-9800/REPORT.md) |

本地历史研究材料集中在 `archive/legacy/`，保留此前的成片、实现和报告。活动项目直接加载自己的模型和抓取序列。上一轮实验的[逐次结果](docs/baseline/trials.csv)随库保存。第三方资产的版本和许可记录见[来源说明](THIRD_PARTY_NOTICES.md)。

### Sophia / YOR 本体

YOR 使用上游的四轮独立转向底盘、双臂、升降柱和原装头腕机位。用以下命令运行一次散箱 NYU 仿真，输出目录应当是一个新目录或尚未包含该种子的目录。

```bash
MUJOCO_GL=egl .conda/bin/python -m arrangement runs/yor 12001 --robot arrangement.yor:YORVisualServo
```

冻结版本、逐场结果与四台机载相机的分工见 [YOR 专项实验报告](experiments/yor-yaw-12500/REPORT.html)。本体适配见 [arrangement/yor.py](arrangement/yor.py)，资产版本及腕相机深度假设见 [YOR 资产说明](arrangement/robots/yor/README.md)。散箱生成、形状文件、控制流程与评分器由两种本体共用。

### 固定机载 RGB-D 实验与版本回退

- [YOR 技术简报与两条回放](docs/yor-rig/AE-brief.html) · [完整报告](docs/yor-rig/REPORT.html) · [相机标定](docs/yor-rig/calibration.md)
- [AE 正式结果](experiments/yor-rig-ae-15300/summary.json)覆盖 20 个独立布局，16 场通过，成功耗时中位数 25.81 分钟，15 场在 30 分钟内通过。目标为 17/20。开发配对单列。
- 每个正式批次在 experiments 下保存配置和评分。runs/yor-rig-frozen-* 保存各版 Python 源码，模型与形状从根目录 arrangement 复用。完整研究 ZIP 另含原始轨迹、日志、历史录像与控制器压缩包。旧报告中指向这些大文件的链接需在完整 ZIP 内打开。

在项目根目录准备独立副本复跑 AE，保留原实验目录。先按上文创建虚拟环境。

```bash
work=$(mktemp -d)
cp -r arrangement "$work/"
cp runs/yor-rig-frozen-ae/arrangement/*.py "$work/arrangement/"
python_bin="$PWD/.venv/bin/python"
(cd "$work" && MUJOCO_GL=egl "$python_bin" -m arrangement trials 15312 --robot arrangement.yor_rig:YORShortCorrectionPivot)
```

更新前的 RBY1 版本为 `2df59d9`，远端分支为 `codex/archive-rby1-2df59d9`。在已有克隆中运行以下命令可在相邻目录打开旧版，同时保留当前工作目录及提交历史。

```bash
git fetch origin
git worktree add -b restore-rby1 ../EgoPush-rby1 2df59d9
```
