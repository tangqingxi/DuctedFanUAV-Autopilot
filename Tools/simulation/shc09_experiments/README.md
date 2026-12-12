# SHC09 Gazebo 仿真实验

在仓库根目录准备 PX4 Gazebo SITL 环境，初始化 `Tools/simulation/gz` 子模块后编译。脚本使用 Gazebo Transport 13 / Messages 10 的 Python 绑定，以及 `pymavlink`、`pyulog`、NumPy 和 Matplotlib。

```bash
git submodule update --init --recursive Tools/simulation/gz
make px4_sitl_default
```

## 实验一 · 定点悬停消融

SHC09 在 NED `[0, 0, -10] m` 定点悬停。滚转和俯仰单轴力矩幅值同取 0.3、0.4、0.5、0.6 N·m，频率分别为 0.2 和 0.4 Hz，持续 30 s。Gazebo 世界系 ENU `+Y` 方向的 0.4 N 外力在实际力矩开始后的 10–12.5 s 和 20–22.5 s 施加。

| 组别 | 外环 | 角速度内环 | 分配器 |
| --- | --- | --- | --- |
| A | PID | PID | INV |
| B | PID | INDI | INV |
| C | INDI | INDI | INV |
| D | INDI | INDI | PCA |

以下命令将四档四组的 16 个试次写入独立输出目录。`SHC09_FEEDBACK_PROFILE=df4` 启用正式试验的反馈滤波与延时参数。

```bash
ablation_root="$PWD/build/px4_sitl_default/hover_ablation_formal_16"
LEVELS="0.3 0.4 0.5 0.6" GROUP_LIST="A B C D" RUNS=1 \
FORCE=0.4 FORCE_FRAME=world_enu \
SHC09_CANDIDATE_A=1 SHC09_RATE_INDI_P="8.070 8.107 17.305" \
SHC09_FEEDBACK_PROFILE=df4 \
SHC09_FORMAL_BUILD_ROOT="$ablation_root/build" \
SHC09_FORMAL_DATA_ROOT="$ablation_root/data" \
  Tools/simulation/shc09_experiments/run_formal_sweep.sh
```

```bash
python3 Tools/simulation/shc09_experiments/verify_formal_runs.py \
  --data-root "$ablation_root/data"
python3 Tools/simulation/shc09_experiments/summarize_formal_px4.py \
  --data-root "$ablation_root/data"
python3 Tools/simulation/shc09_experiments/summarize_formal_groundtruth.py \
  --data-root "$ablation_root/data"
```

`formal_16_px4.csv` 以 PX4 估计位置为主，`formal_F040_16.csv` 用于对照 Gazebo 真值。沿力指标取世界系 ENU `+Y` 对应的 NED `+X`，统计窗口由 `wrench.csv` 的实测施力时刻确定。

## 实验二 · 舵面固定偏置下的偏航跟踪

C、D 使用实验一的控制器参数，并分别采用 INV 和 PCA。六舵固定偏置为 `[-16, +16, +16, +16, -16, -16]°`，分配舵命令限位为 ±24°。偏置下稳定 10 s 后，跟踪相对初始航向 ±45°、周期 4 s 的方波。

```bash
bias_root="$PWD/build/px4_sitl_default/servo_bias_exp2_final"
Tools/simulation/shc09_experiments/run_case.sh C_b16 3 16 "$bias_root/C_b16"
Tools/simulation/shc09_experiments/run_case.sh D_b16 6 16 "$bias_root/D_b16"
python3 Tools/simulation/shc09_experiments/analyze_servo_bias.py --run "$bias_root/C_b16"
python3 Tools/simulation/shc09_experiments/analyze_servo_bias.py --run "$bias_root/D_b16"
```

`metrics_final.json` 从 ULog 中的首次 +45° 指令起取 8 s，统计航向误差、重构力矩残差、舵命令、实际舵角及 PCA 缩放。PCA 的 `solver_rho` 和回退用 `control_allocator_diagnostics` 实例 1，`servo.csv` 保留六舵原始命令、偏置后目标及实际关节角。

两项实验的原始 ULog、配套 CSV 和结果表随 `GNC_expermentions` 数据包交付。
