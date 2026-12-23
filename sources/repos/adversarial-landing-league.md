# RocketNeurons/adversarial-landing-league 开源代码与策略库

- **仓库 URL：** <https://github.com/RocketNeurons/adversarial-landing-league>
- **发布版本：** `v1.1`（2026-12-11，`v1.1: policies, run records and videos of the paper`）；较早 `v1.0`（2026-12-07）
- **核对快照：** `main` 分支（`pushed_at`: `2026-12-14T15:06:08Z`，14 stars）
- **对应论文：** <https://arxiv.org/abs/2612.22440>（[`sources/papers/adversarial_landing_league_arxiv_2612_22440.md`](../papers/adversarial_landing_league_arxiv_2612_22440.md)）
- **许可证：** **MIT License**
- **开源状态判定：** **已开源**（含完整 C/CUDA 仿真环境、双策略 PPO/联赛训练代码、配置、单元测试、144 个论文训练权重、图表脚本及评估数据）。

## 核心目录与模块

- `ocean/`：基于 PufferLib 4.0（commit 钉定于 `deps.lock`，通过 `patches/pufferlib.patch` 最小化补丁集成）的 C 语言 6-DoF 着陆仿真器：
  - `ocean/planetary_landing_6dof/planetary_landing_6dof.h` / `binding.c` — RK4 6-DoF 动力学、五通道有界扰动滤波器、精确 RCS 力矩权威度检查与接触模型。
  - `ocean/planetary_landing_6dof_adversarial/binding.c` — 对抗双策略环境绑定（供 `league/` 使用）。
  - `ocean/planetary_landing_6dof_nominal/` — 标称单策略环境绑定（供 Stage 1 `pi_0` 原生训练使用）。
- `league/`：Python 训练与联赛编排框架：
  - `foundation.py` — Stage 1–3 预热与 Protein 超参搜索（生成 `pi_0`、`pi_S`、`alpha_0`）。
  - `league.py` — `League` 类实现非对称联赛主循环（`attack` → `strengths`/`pfsp` → `defend` → `promote` 晋级门控 → `audit` 新对手审计与 cross-play），支持从前序联赛 `replay` 续跑（论文 10 轮 = 8 轮基础 + 2 轮扩展）。
  - `train.py` — CLI 训练/评估入口（`main()`、`evaluate_lane_quota`），支持 `--train-role lander|adversary`、`--opponent-pool`、`--lander-pool`、`--anchor-checkpoint`、`--eval-only`。
  - `policy.py` — `MinGRUPolicy`（线性编码器 + 3×128 MinGRU 并行扫描 `_linear_scan` + 线性解码器 + 状态无关 `logstd`），与 PufferLib 原生权重 16-byte 对齐兼容。
  - `ppo.py` — `gaussian_gae` 与 `ppo_update`（含 KL 早停与锚点策略 retention KL 约束）。
  - `disturbances.py`、`opponents.py`、`runner.py`、`evaluation.py`、`checkpoints.py`、`config.py`、`jobs.py`、`layout.py`、`seeding.py`。
- `configs/`：`env_adversarial.ini`、`env_nominal.ini`、`foundation.json`、`league.json`（8 轮主配置）、`league_extension.json`（第 9–10 轮扩展配置）。
- `scripts/`：
  - `evaluate.py` — 按论文协议在 CPU/GPU 上评估任意策略 vs `none`/`random`/对手 `.pt`。
  - `repeat_league.py` — 基于已发布 `pi_0`/`pi_S`/`alpha_0` 用新种子复现联赛（支持 `--smoke --device cpu` 轻量试跑）。
  - `league_summary.py`、`league_swap.py`、`longer_training.py`、`render_flight.py`、`download_checkpoints.sh`、`setup_pufferlib.sh`、`fetch_asset.sh`。
- `results/`、`figures/`、`render/`、`docs/`（`GUIDE.md`、`TRAINING.md`、`environment.md`）、`tests/`、`tools/`。

## 环境与典型入口

- **CPU 推理 / 复核 / 迷你试跑：** Linux x86-64（含 WSL 2），8 GB 磁盘；`make smoke` 编译 CPU 扩展并跑 37 个测试，`make checkpoints` 下载 144 个论文策略权重（264 MB）。
- **GPU 训练：** 需支持 CUDA 12（`nvcc`）的 NVIDIA GPU（论文使用单卡 L40 / L40S；标称 `3.4×10⁶` steps/s，对抗 `1.5–3×10⁵` steps/s，一轮约 5–6 小时）。
- **常用命令（摘自官方 `Makefile` 与 `README.md`）：**
  ```bash
  make smoke                                      # 拉取/补丁 PufferLib，编译 CPU 环境并跑测试
  make checkpoints                                # 下载论文 144 个策略权重
  python scripts/evaluate.py --lander checkpoints/pi_L_10.pt --opponent checkpoints/alpha_0.pt --severity 0.5 --episodes 256 --lanes 128
  python scripts/repeat_league.py --seed 1 --name my-first-league --smoke --device cpu --slots 2
  make foundation && make league && make league-extension   # GPU 完整复现
  ```

## 映射到 wiki

- [`wiki/entities/paper-adversarial-landing-league.md`](../../wiki/entities/paper-adversarial-landing-league.md)
