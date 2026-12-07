# What Matters in Learning from Offline Human Demonstrations for Robot Manipulation（arXiv:2108.03298）

> 来源归档（ingest）

- **标题：** What Matters in Learning from Offline Human Demonstrations for Robot Manipulation
- **类型：** paper
- **原始链接：**
  - arXiv：https://arxiv.org/abs/2108.03298
  - PDF：https://arxiv.org/pdf/2108.03298
  - CoRL 2022 正式论文与 PDF：https://proceedings.mlr.press/v164/mandlekar22a.html
  - 研究页：https://robomimic.github.io/study/
  - 代码：https://github.com/ARISE-Initiative/robomimic
- **作者：** Ajay Mandlekar、Danfei Xu、Josiah Wong、Soroush Nasiriany、Chen Wang、Rohun Kulkarni、Li Fei-Fei、Silvio Savarese、Yuke Zhu、Roberto Martín-Martín
- **会议：** Conference on Robot Learning (CoRL)，PMLR 164，2022
- **入库日期：** 2026-10-17
- **核对范围：** 通读 `arXiv:2108.03298v2` 全文（共 36 页：Abstract、Sections 1–5、Appendix A–L 及 Tables 1–29），核对任务配置、数据采集、超参数消融与真实机械臂实验结果。
- **通读：** 已完成
- **一句话说明：** 系统研究人工离线示范数据上的机器人操作策略学习，比较模仿学习与离线强化学习方法，并分析示范质量、历史观测、相机视角、超参数及策略评估对结果的影响。

## 核心论文摘录（原文核对）

### 1) 研究设置：任务、数据来源与观测模态

- **链接：** https://arxiv.org/abs/2108.03298
- **摘录要点：**
  - **8 项操作任务（5 仿真 + 3 真机）**：仿真基于 MuJoCo / robosuite（Franka Panda 臂，20 Hz 动作输出 + 500 Hz 操作空间控制 OSC），包含 Lift、Can、Square、Transport（双臂协作）、Tool Hang（高精度插装与挂扳手）；真机在 Franka Panda 上采用前视 Intel RealSense SR300 与腕部 RealSense D415 相机，复现 Lift (Real)、Can (Real) 与 Tool Hang (Real)。
  - **三类数据来源**：Machine-Generated（MG，基于 RLkit SAC 检查点采样，Lift 1500 条 / Can 3900 条）、Proficient-Human（PH，单名熟练操作者 RoboTurk 遥操作 200 条，双臂 Transport 为 300 条）、Multi-Human（MH，6 名不同熟练度操作者各 50 条共 300 条，分为 Better/Okay/Worse 三组），另设诊断集 Can-Paired（100 个初始状态各配 1 条成功与 1 条失败轨迹，共 200 条）。
  - **比较 6 种离线算法**：BC、BC-RNN、HBC（分层行为克隆，高层 cVAE 预测 $T$ 步后子目标 + 低层条件 BC-RNN）以及离线 RL 方法 BCQ、CQL、IRIS（高层 cVAE 采样 + BCQ 价值选择），统一使用二值任务完成稀疏奖励，每组实验按 3 个随机种子汇报训练期最高成功率（每轮评估 50 条 rollout）。
- **对 wiki 的映射：** [robomimic 框架实体](../../wiki/entities/robomimic.md)、[模仿学习](../../wiki/methods/imitation-learning.md)、[强化学习](../../wiki/methods/reinforcement-learning.md)

### 2) 结论：历史依赖模型显著优于无历史基线，而离线 RL 在人工数据上受挫

- **链接：** https://arxiv.org/abs/2108.03298
- **摘录要点：**
  - 人类遥操作轨迹具有非马尔可夫性（受遥操作器、此前动作与回合历史影响）。低维观测下（Table 1），BC-RNN 在 Transport (PH) 上达到 `71.3%`（BC 仅 `17.3%`），在 Square (MH) 上达到 `78.0%`（BC 为 `52.7%`）；图像观测下（Table 3），BC-RNN 在 Tool Hang (PH) 上达到 `67.3%`（BC 为 `20.0%`），在 Square (PH) 上达到 `82.0%`（BC 为 `62.0%`）。
  - 离线 RL（BCQ、CQL）在机器生成数据 Lift (MG)/Can (MG) 上表现较好（低维 BCQ 达 `91.3%` / `75.3%`），但在人工混合质量数据上明显下滑（Square (MH) 上 BCQ 仅 `14.0%`、CQL 仅 `0.7%`）；即便在成对好坏轨迹 Can-Paired 上，BCQ 仅 `44.7%`、CQL 仅 `6.0%`，而融合时间抽象与价值选择的 IRIS 达到 `75.3%`（高于 BC-RNN 的 `70.0%`）。
  - 对 BCQ 启用论文原版扰动 actor（Perturbation Actor）在人工数据上会出现灾难性掉点（Can (PH) 从 `88.7%` 跌至 `8.0%`），关闭扰动 actor 对人工数据更稳健。
- **对 wiki 的映射：** [robomimic 框架实体](../../wiki/entities/robomimic.md)、[模仿学习](../../wiki/methods/imitation-learning.md)

### 3) 观测空间、超参数与离线策略选择的工程敏感性

- **链接：** https://arxiv.org/abs/2108.03298
- **摘录要点：**
  - **观测设计**：在低维状态中额外加入末端速度（`+EEF Vel`）或关节角/关节速度（`+Joint`）会导致严重过拟合掉点（Square/Transport (PH, ld) 上 BC-RNN 从 `84.0%`/`71.3%` 跌至 `42.7%`/`8.7%` 与 `39.3%`/`10.0%`）；图像策略中移除随机裁剪像素平移增强（`-Rand`）或腕部相机（`-Wrist`）同样导致大幅下降（Square (PH, im) 去掉 `-Rand` 跌至 `43.3%`，Transport (PH, im) 去掉 `-Wrist` 跌至 `41.3%`）。
  - **超参数与模型结构**：图像 BC-RNN 若将学习率从 `1e-4` 增至 `1e-3`，Square (PH, im) 从 `82.0%` 跌至 `41.3%`；去掉 GMM 多模态输出头会拖累多人类数据（Transport (MH, ld) 从 `65.3%` 跌至 `27.3%`）；使用浅层卷积替代 ResNet-18 + SpatialSoftmax 也会导致显著性能下降（Square (PH, im) 跌至 `50.0%`）；GMM 测试时将各模态标准差固定为 `1e-4`（Low-Noise Evaluation）总体有利。
  - **验证损失与最终检查点不可靠**：在 Square/Transport (PH) 上，按最低验证损失选模型在 Transport (PH, ld) 仅 `11.3%`（图像仅 `16.0%`），甚至验证损失随 epoch 持续上升时任务成功率仍在上升；按末轮检查点选模型也常低于峰值 `10%–100%` 相对幅度。
- **对 wiki 的映射：** [robomimic 框架实体](../../wiki/entities/robomimic.md)、[在线与离线 RL 对比](../../wiki/comparisons/online-vs-offline-rl.md)

### 4) 数据规模与真机迁移实验（Franka Panda）

- **链接：** https://arxiv.org/abs/2108.03298
- **摘录要点：**
  - **数据规模消融**：在 20% 采样下，简单任务 Lift/Can 已能达到 `76.7%–100%` 成功率，而复杂任务 Square/Transport (PH, ld) 分别跌至 `38.7%` 与 `6.7%`（全量 100% 为 `84.0%` 与 `71.3%`），说明高难度长程任务仍显著受益于更大规模人工数据。
  - **真机验证（未针对真机调参，直接复用仿真超参数，汇报末轮检查点 30 次 rollout 成功率）**：BC-RNN 在 Lift (Real) 达到 `96.7%`，Can (Real) 达到 `73.3%`，高难度装配任务 Tool Hang (Real) 达到 `3.3%`；在 Can (Real) 上去掉随机裁剪（`-Rand`）跌至 `26.7%`，去掉腕部相机（`-Wrist`）跌至 `43.3%`，直接印证仿真消融结论可迁移到真机。
- **对 wiki 的映射：** [robomimic 框架实体](../../wiki/entities/robomimic.md)、[Sim2Real](../../wiki/concepts/sim2real.md)

## 对 wiki 的映射（汇总）

- [robomimic 框架实体](../../wiki/entities/robomimic.md) — 统一介绍框架、数据、算法、复现和适用边界
- [模仿学习](../../wiki/methods/imitation-learning.md) — BC、BC-RNN 与 HBC 的方法背景
- [强化学习](../../wiki/methods/reinforcement-learning.md) — BCQ、CQL、IRIS 等离线 RL 对照
- [在线与离线 RL 对比](../../wiki/comparisons/online-vs-offline-rl.md) — 固定数据学习的评估与分布偏移问题
