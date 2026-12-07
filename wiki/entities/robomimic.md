---
type: entity
project_id: robomimic
project: https://robomimic.github.io/
code: https://github.com/ARISE-Initiative/robomimic
arxiv: "2108.03298"
tags: [robot-learning, imitation-learning, offline-rl, manipulation, dataset, stanford, ut-austin]
status: complete
updated: 2026-12-07
summary: "robomimic 是机器人示范学习与离线强化学习框架，提供统一的数据集格式、算法实现、训练评测工具和可复现实验；原始 CoRL 研究揭示示范质量、历史信息、观测选择与策略评估对结果的影响。"
related:
  - ../methods/imitation-learning.md
  - ../methods/reinforcement-learning.md
  - ../comparisons/online-vs-offline-rl.md
  - ../concepts/sim2real.md
  - ./mimicgen.md
sources:
  - ../../sources/repos/robomimic.md
  - ../../sources/sites/robomimic.md
  - ../../sources/papers/robomimic_arxiv_2108_03298.md
original:
  - ../../sources/papers/robomimic_arxiv_2108_03298.md
  - ../../sources/repos/robomimic.md
---

# robomimic

robomimic 是 ARISE Initiative 发布的机器人示范学习研究框架。它把数据集、离线模仿学习与强化学习算法、训练配置和评估工具组织在统一接口下，方便在同一批机器人操作示范上比较方法。项目不是某一种策略算法，也不是即插即用的人形机器人部署系统。

## 一句话定义

一个围绕机器人操作离线示范数据构建的模块化研究工具箱：用统一 HDF5 数据约定、算法接口和评估流程，比较行为克隆及离线强化学习策略。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| BC | Behavioral Cloning | 直接从观测回归示范动作 |
| RNN | Recurrent Neural Network | 用历史信息建模连续决策 |
| HBC | Hierarchical Behavioral Cloning | 高层预测子目标、低层生成动作序列 |
| RL | Reinforcement Learning | 从奖励信号优化策略的学习范式 |
| HDF5 | Hierarchical Data Format 5 | 官方数据集采用的分层文件格式 |
| IRIS | Implicit Reinforcement without Interaction at Scale | 论文比较的离线强化学习算法之一 |

## 为什么重要

- **比较更可复现：** 同一数据格式和训练管线让研究者能把算法差异与数据差异分开检查，而不是每篇工作各自维护不兼容的脚本。
- **数据本身进入研究问题：** 原始 CoRL 研究不仅比较算法，还系统改变示范熟练度、数据规模、状态/图像观测和仿真/真实任务。
- **对模仿学习工程有直接启发：** 人类示范会受到未观测的操控器状态和动作历史影响；把策略做成只看当前帧的回归器，可能漏掉决策上下文。
- **边界明确：** 框架强调可复现实验与算法比较；迁移到新机器人仍需实现环境适配、观测与动作映射及控制接口。

## 核心原理

### 统一的数据与训练接口

官方兼容数据通常存为单个 HDF5 文件，包含多个轨迹组。每条轨迹可记录观测 `obs`、下一时刻观测 `next_obs`、动作 `actions`、奖励 `rewards`、终止信号 `dones`，并携带环境配置等元数据（`env_args`）。图像按通道后置格式保存；官方约定动作通常归一化到 `[-1, 1]`（策略输出层经 `tanh` 约束）。数据集可通过 mask/filter key（`filter_by_attribute`）对轨迹切分，例如 90% 训练集与 10% 验证集；`SequenceDataset`（`robomimic/utils/dataset.py`）支持按 `seq_length` / `frame_stack` 抽取子序列，并提供 `all` / `low_dim` / `None` 三档内存缓存。

一个常见实验路径是：

演示数据 → HDF5 预处理 / 观测抽取 → 配置算法与观测模态 → 训练策略 → 环境回放评估

```mermaid
flowchart LR
  A["示范轨迹 / 环境记录"] --> B["HDF5 数据与观测处理"]
  B --> C["算法与训练配置"]
  C --> D["策略检查点"]
  D --> E["仿真或真实环境回放评估"]
```

### 算法族与研究论文

原始 CoRL 2022 研究（`arXiv:2108.03298`）以固定二值稀疏完成奖励比较六种离线方法，仿真采用 20 Hz 7 维末端增量位姿+夹爪控制（底层 500 Hz OSC），图像编码统一采用 ResNet-18 + SpatialSoftmax（64 关键点）并配合随机裁剪像素平移增强：

| 类别 | 方法 | 核心区别 |
|------|------|----------|
| 模仿学习 | BC | 当前观测到动作的直接监督回归（含 GMM 多模态输出头） |
| 模仿学习 | BC-RNN | 2 层 LSTM 对长度为 10 的子序列建模，推理时每 $T$ 步刷新隐藏状态 |
| 模仿学习 | HBC | 高层 cVAE 预测未来 $T$ 步观测子目标，低层条件 BC-RNN 生成动作序列 |
| 离线 RL | BCQ | 用生成模型（cVAE/GMM）约束采样动作并选 Q 值最高者（人类数据建议关闭扰动 actor） |
| 离线 RL | CQL | 对分布外动作施加保守 Q 值正则下界（实验中采用确定性备份与 Lagrange 变体） |
| 离线 RL | IRIS | 高层 cVAE 子目标采样 + BCQ 价值函数筛选，低层单模态控制实现时间抽象 |

robomimic 后续版本继续扩展算法与环境栈：`v0.3` 引入 `BC-Transformer`、`IQL` 与 DeepMind `mujoco` Python 绑定；`v0.4` 升级至 `robosuite v1.5.1` 并将仿真数据集迁移至 Hugging Face（`amandlek/robomimic`）；`v0.5`（2025-06）进一步加入 `DiffusionPolicyUNet`（`algo/diffusion_policy.py`，将 `obs_encoder` 的 BatchNorm 替换为 GroupNorm 以配合 EMA）、多数据集训练与语言条件策略（`LANG_EMB_OBS_KEY`）。

### 数据集范围

CoRL 研究涵盖 5 项仿真任务（Lift、Can、Square、双臂协作 Transport、高精度装配 Tool Hang）与 3 项 Franka Panda 真机任务（Lift、Can、Tool Hang），数据来源分三类：

- **Machine-Generated (MG)**：由 SAC 训练过程检查点采样的混合质量数据（Lift 1,500 条、Can 3,900 条）。
- **Proficient-Human (PH)**：单名熟练操作者（Transport 为双人）通过 RoboTurk 采集的 200 条示范（Transport 为 300 条）。
- **Multi-Human (MH)**：6 名熟练度分层的操作者（Better / Okay / Worse 各 2 人）每人 50 条共 300 条，可拆分子集测试次优混合数据；另有 **Can-Paired** 诊断集（100 个初始状态各配 1 条成功与 1 条失败轨迹）。

官方 `v0.1` 数据文档指出：原始 CoRL 数据基于 `mujoco-py` 的 `robosuite offline_study` 分支，而新版 `v1.5` 数据基于 DeepMind `mujoco` 的 `robosuite v1.5.1`，二者学习结果不保证逐项完全一致；如需严格复现原始分支结果需切回 `robomimic v0.2.0`。

## 实验与评测

通读 `arXiv:2108.03298v2` 全文（Tables 1–29 与 Appendices B–L）的核心实证结论包括：

1. **历史依赖策略在人类数据上大幅领先：** 低维观测下 BC-RNN 在 Transport (PH) 达 `71.3%`（BC 仅 `17.3%`）、Square (MH) 达 `78.0%`（BC 为 `52.7%`）；图像观测下 BC-RNN 在 Tool Hang (PH) 达 `67.3%`（BC 为 `20.0%`）、Square (PH) 达 `82.0%`（BC 为 `62.0%`）。
2. **混合质量人工数据挑战现有离线 RL：** BCQ 在机器生成 Lift (MG)/Can (MG) 达 `91.3%` / `75.3%`，但在 Square (MH) 跌至 `14.0%`、CQL 仅 `0.7%`；即便在诊断集 Can-Paired 上，BCQ（`44.7%`）与 CQL（`6.0%`）仍显著落后于引入时间抽象的 IRIS（`75.3%`）和 BC-RNN（`70.0%`）。
3. **验证损失不能代替策略回放：** 在 Square/Transport (PH) 上，按最低验证损失选检查点会导致相对性能下降高达 `10%–100%`（低维 Transport 仅 `11.3%`，图像仅 `16.0%`），且后期验证损失上升时任务成功率仍可能继续提高；即使把验证集比例从 10% 提到 30% 仍无法解决该失配。
4. **观测设计决定过拟合与对齐能力：** 低维状态额外加入末端速度（`+EEF Vel`）或关节状态（`+Joint`）会引发严重过拟合（Square (PH, ld) 从 `84.0%` 分别降至 `42.7%` 与 `39.3%`）；图像策略去掉随机裁剪（`-Rand`）或腕部相机（`-Wrist`）会重挫精度（Square 去掉 `-Rand` 降至 `43.3%`，Transport 去掉 `-Wrist` 降至 `41.3%`）。
5. **仿真超参直接迁移真机，但复杂任务仍有明显落差：** 零真机调参直接复用仿真超参时，BC-RNN 末轮检查点在 Lift (Real) 达 `96.7%`、Can (Real) 达 `73.3%`，但高难度多阶段装配 Tool Hang (Real) 仅 `3.3%`；同时在 Can (Real) 上消融 `-Rand`（`26.7%`）与 `-Wrist`（`43.3%`）复现了仿真结论。

## 源码运行时序图

官方入口命令（取自仓库 `docs/introduction/getting_started.md`）：`python robomimic/scripts/train.py --config robomimic/exps/templates/bc.json --dataset datasets/lift/ph/low_dim_v141.hdf5 --debug`，训练得到的检查点再用 `python robomimic/scripts/run_trained_agent.py --agent <ckpt> ...` 回放评估。

```mermaid
sequenceDiagram
    autonumber
    participant U as 用户命令行
    participant T as scripts/train.py
    participant F as utils/file_utils.py
    participant D as utils/dataset.py SequenceDataset
    participant A as algo/bc.py BC
    participant E as envs/env_robosuite.py EnvRobosuite
    participant R as run_trained_agent.py
    U->>T: 传入 config json 与 HDF5 数据集路径
    T->>T: config_factory 读取并更新配置
    T->>F: get_env_metadata_from_dataset 读取环境元数据
    T->>D: TrainUtils.load_data_for_training 构建训练集与验证集
    T->>A: algo_factory 创建算法模型
    loop 每个 epoch
        T->>D: DataLoader 取出序列批数据
        T->>A: process_batch_for_training 与 train_on_batch
        opt 满足 rollout.rate 条件
            T->>E: create_env_from_metadata 创建的环境 reset 与 step
            E-->>T: 观测 奖励 成功标志
        end
        T->>T: TrainUtils.save_model 写出检查点
    end
    U->>R: 传入 --agent 检查点路径
    R->>F: policy_from_checkpoint 与 env_from_checkpoint
    R->>E: rollout 循环中 policy 产生动作并 env.step
```

图依据：`ARISE-Initiative/robomimic@d309eae`（2026-12-07 核对），通读了 `robomimic/scripts/train.py`、`robomimic/scripts/run_trained_agent.py`、`robomimic/utils/train_utils.py`（`load_data_for_training` / `run_epoch` / `run_rollout`）、`robomimic/algo/algo.py`（`RolloutPolicy`）与 `robomimic/envs/env_robosuite.py`，并核对了 `robomimic/utils/dataset.py` 与 `algo/bc.py` 的相关接口；未下载数据集与权重，也未实际运行训练。

## 工程实践

- **先确认数据与仿真器分支：** 论文原版实验基于 `mujoco-py` 的 `robosuite offline_study` 分支（对应 `robomimic v0.2.0`），当前主线 `v0.4+` 已迁移至 DeepMind `mujoco` 与 `robosuite v1.5.1`；复现前需先核对脚本与数据版本。
- **固定轨迹划分与评估协议：** 用 `filter_by_attribute` 明确训练/验证轨迹，并开启周期性环境 rollout（评估 50 条轨迹）；不要仅凭验证损失或最后一个 epoch 选择检查点。
- **先建立低维基线并精简本体感觉：** 先用低维状态验证管线，避免盲目加入末端速度或关节速度导致过拟合；进入图像策略时务必开启腕部相机与随机裁剪平移增强（例如 `84×84 → 76×76`）。
- **遵循论文实证超参基线：** BC-RNN 推荐学习率 `1e-4`、5 模态 GMM 动作头（评测时采用 `1e-4` 低噪声标准差 LNE）、隐藏层 `400`（低维）/`1000`（图像）且不再叠加大型 MLP；若使用 BCQ 处理人类数据，关闭扰动 actor。
- **保留动作与观测契约：** 新环境包装层需明确 20 Hz 动作频率、末端/夹爪 `[-1, 1]` 归一化约定、观测字段、时间步和终止条件；使用 `DiffusionPolicyUNet` 时注意将视觉编码器 BatchNorm 替换为 GroupNorm 以兼容 EMA。

| 项目 | 官方入口 |
|------|----------|
| 源码与训练示例 | [ARISE-Initiative/robomimic](https://github.com/ARISE-Initiative/robomimic) |
| 安装、算法和教程 | [robomimic 文档](https://robomimic.github.io/docs/) |
| CoRL 数据集说明 | [数据与复现实验](https://robomimic.github.io/docs/datasets/robomimic_v0.1.html) |
| 仿真数据集（v1.5） | [robomimic Hugging Face](https://huggingface.co/datasets/amandlek/robomimic/tree/main/v1.5) |

## 局限与风险

- **任务范围以操作为主：** 原始基准是机械臂操作，不能据此推断其包含人形全身运动数据或人形控制器。
- **离线数据覆盖限制策略：** 策略主要从固定数据分布中学习；未覆盖的状态和动作会带来分布偏移风险。
- **数据质量和采集过程不可忽略：** 操作者差异、失败样本、遥操作器和历史动作都可能影响学习结果。
- **训练验证与实机成功率不等价：** 需要以目标环境 rollout 检查实际行为，真实部署还需单独处理安全、延迟和硬件接口。
- **版本之间结果不保证一致：** 新版框架、仿真器和数据处理更新后，应按具体版本重新核验基线。

## 关联页面

- [模仿学习](../methods/imitation-learning.md)
- [强化学习](../methods/reinforcement-learning.md)
- [在线与离线 RL 对比](../comparisons/online-vs-offline-rl.md)
- [Sim2Real](../concepts/sim2real.md)
- [MimicGen](./mimicgen.md)

## 参考来源

- [robomimic 官方代码仓库归档](../../sources/repos/robomimic.md)
- [robomimic 官方项目与研究页归档](../../sources/sites/robomimic.md)
- [论文来源归档](../../sources/papers/robomimic_arxiv_2108_03298.md)
- [CoRL 2022 正式论文（PMLR）](https://proceedings.mlr.press/v164/mandlekar22a.html)
- [官方 v0.1 数据与复现文档](https://robomimic.github.io/docs/datasets/robomimic_v0.1.html)

## 推荐继续阅读

- [官方研究页：What Matters in Learning from Offline Human Demonstrations for Robot Manipulation](https://robomimic.github.io/study/)
- [模仿学习](../methods/imitation-learning.md)
- [在线与离线 RL 对比](../comparisons/online-vs-offline-rl.md)
