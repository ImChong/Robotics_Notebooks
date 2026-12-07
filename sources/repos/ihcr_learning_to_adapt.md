# ihcr/learning_to_adapt

> 来源归档

- **标题：** Learning to Adapt through Bio-Inspired Gait Strategies for Versatile Quadruped Locomotion（官方代码与图表数据）
- **类型：** repo
- **组织：** IHCR（Imperial Humanoid and Cognitive Robotics；论文作者 Joseph Humphreys, Chengxu Zhou）
- **代码：** <https://github.com/ihcr/learning_to_adapt>
- **论文：** <https://doi.org/10.1038/s42256-025-01065-z>（摘录见 [`sources/papers/learning_to_adapt_nature_2025.md`](../papers/learning_to_adapt_nature_2025.md)）
- **核心依赖：** 原 README 所列子模块 `ihcr/bio_gait` 当前返回 404，其 C++ 源码已内置于本仓 `src/` 与 `srcpy/`（Colcon 编译）；**RaiSim** ≥1.1.6；PyTorch（测试 1.10.2+cu113）；Ubuntu 20.04 + Python 3.9
- **入库日期：** 2026-06-06
- **核对范围：** 通读 `ihcr/learning_to_adapt@2066cbc` 的 `README.md`、`configs/loco_bio_gs_unified.yaml`、`scripts/run_demo.py`、`python/learning_to_adapt/`（`obs_manager.py`、`policy_manager.py`、`joint_controller_simple_PD.py`、`robot.py`、`engine_interface.py`、`raisim.py`、`network_module.py`）、`include/learning_to_adapt/gait_type.hpp`、`srcpy/learning_to_adapt/module.cpp` 与 `src/learning_to_adapt/gait_scheduler.cpp`；仅含推理/演示脚本、预训练权重（`policies/pi_loco/full.pt` 与 `policies/pi_gs/full.pt`）及图表数据，不含 RL 训练代码
- **通读：** 已完成
- **一句话说明：** Nature MI 2025 四足 **多步态 DRL + 生物力学步态选择** 的 **demo 脚本、配置与论文图表复现数据**；非 IsaacGym 栈，适合对照 **RaiSim + 分层 πG/BGS/πL** 实现。

## 仓库内容

| 路径 / 命令 | 说明 |
|-------------|------|
| `scripts/run_demo.py` | 加载 `configs/loco_bio_gs_unified.yaml` 运行可视化 demo；以 `simulation_dt=0.002s`、`loco_policy_dt=0.002s`、`gs_policy_dt=0.01s` 步进 |
| `configs/loco_bio_gs_unified.yaml` | A1 关节顺序与力矩限幅（hip 20 / thigh&calf 55 Nm）、PD 增益（$K_p=25, K_d=1$）、`pi_loco`（69→12, `action_std=0.8`）与 `pi_gs`（66→8, Categorical）结构 |
| `python/learning_to_adapt/` | `ObsManager` 组装 69/66 维观测；`PolicyManager` 载入 `full.pt` 与 `mean.csv`/`var.csv`（注：`pi_gs` 在 `run_demo.py` 中传 `nn.Tanh`）；`JointController` 限幅 PD 计算 |
| `policies/pi_loco/`、`policies/pi_gs/` | 附带预训练权重 `full.pt` 与归一化统计量；仓库不含训练脚本 |
| `data/` | 论文各 figure 对应原始数据（标签与正文一致） |
| `src/learning_to_adapt/` & `srcpy/` | 内置 C++ `GaitScheduler` 与 pybind11 绑定（`active_gaits = [0, 3, 4, 7, 9, 11, 12, 13]` 对应 8 步态） |

### 可用 demo

| 名称 | 场景 |
|------|------|
| `sprint` / `sprint_terr` | 直线冲刺；平地 vs rough 上 **效率 + 稳定性** 步态选择 |
| `stresstest` / `stresstest_terr` | 复杂速度命令；rough 下 locomotion + gait selection 联合适应 |
| `planks` | 松散木材；**辅助步态（pronk/bound/hop/limp）** 与名义步态联合恢复 |
| `allgaits` / `allgaits_terr` | 手动循环 **全部 8 步态** |

## 与本仓库知识的关系

| 主题 | 关系 |
|------|------|
| [Learning to Adapt 论文实体](../../wiki/entities/paper-learning-to-adapt-bio-inspired-quadruped-gait.md) | 方法正文与实验归纳 |
| [Gait Generation](../../wiki/concepts/gait-generation.md) | **BGS + πG** 作为 RL 步态调度与切换的 Nature 级参考 |
| [Locomotion 任务页](../../wiki/tasks/locomotion.md) | **盲本体多步态 sim2real** 代码侧入口 |
| [Walk These Ways（MoB）](../../wiki/entities/paper-walk-these-ways-quadruped-mob.md) | 同为 **多样步态/行为** 但接口为 **行为参数 b** 而非 **Γ\* + BGS** |

## 对 wiki 的映射

- 与论文源文件成对维护：**[`sources/papers/learning_to_adapt_nature_2025.md`](../papers/learning_to_adapt_nature_2025.md)** → **[`wiki/entities/paper-learning-to-adapt-bio-inspired-quadruped-gait.md`](../../wiki/entities/paper-learning-to-adapt-bio-inspired-quadruped-gait.md)**
