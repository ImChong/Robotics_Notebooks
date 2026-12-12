---
type: entity
tags:
- paper
- humanoid
- loco-manipulation
- robot-free
- egocentric-demonstration
- imitation-learning
- vla
- sonic
- unitree-g1
- beihang
- shanghai-innovation-institute
- alibaba
status: complete
updated: 2026-12-12
arxiv: '2609.38046'
venue: arXiv 2026
project: https://lambdahumanoid.github.io/EgoAlign/
code: https://github.com/LambdaHumanoid/EgoAlign
summary: 'EgoAlign（arXiv:2609.38046v3，北航/上海创智学院/川大/阿里巴巴 ATH）把第一视角人类示范适配为 SONIC 可执行的机器人监督：PICO 4 Ultra + 双 GoPro 采集结合实时 SONIC–MuJoCo 反馈、人体→G1 上半身尺度对齐（1.55m→1.25m）与最多两轮控制器在环正割增益细化（滞后补偿右手掌误差 14.27→1.65 cm），再因果 50 Hz 重放重建 43D 动作前状态与 76D 动作目标，仅用人类数据微调 π0.5 实现 Unitree G1 长程 10 m 搬运（Direct 65%、Multi 40%）与未见目标导航（65–70%）零样本真机部署。'
related:
- ./alibaba.md
- ./paper-lambda0-egocentric-human-pretraining.md
- ../tasks/loco-manipulation.md
- ../methods/imitation-learning.md
- ../methods/vla.md
- ../concepts/whole-body-control.md
- ../concepts/motion-retargeting.md
- ./paper-halomi-humanoid-loco-manipulation.md
- ./paper-notebook-humanoid-manipulation-interface.md
- ./unitree-g1.md
sources:
- ../../sources/papers/egoalign_arxiv_2609_38046.md
- ../../sources/sites/egoalign-project.md
- ../../sources/repos/egoalign.md
original: ../../sources/papers/egoalign_arxiv_2609_38046.md
institutions:
- alibaba
project_id: egoalign
---

# EgoAlign: Bridging the Human–Humanoid Gap for Long-Range Loco-Manipulation

**EgoAlign** 是北京航空航天大学、上海创智学院、四川大学与阿里巴巴集团（Alibaba Token Hub 实习项目，ATH）联合发表的无机器人全身移动操作示范适配框架（arXiv:2609.38046v3），无需采集物理人形遥操作数据即可让微调后的 VLA 策略在 **Unitree G1** 上零样本执行约 10 m 搬筐、位置泛化导航与脚踏垃圾桶交互。

## 一句话定义

结合**采集期实时 SONIC–MuJoCo 执行反馈**、**面向目标机器人骨架的边界约束上半身尺度对齐与两轮控制器在环残差细化（Secant-Gain Refinement）**，以及**动作前本体状态与同拍运动 token 的 50 Hz 因果仿真重建**，将可穿戴第一视角人类示范转换为与连续全身控制器完全兼容的配对监督用于纯人类数据微调 VLA。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| WBC | Whole-Body Control | 本文选用公开连续全身运动跟踪接口 **SONIC**（50 Hz 执行） |
| SMPL | Skinned Multi-Person Linear Model | 连接人体动捕与 G1 运动适配的 24 关节标准化人体拓扑骨架 |
| VLA | Vision-Language-Action | 基于人类观测与指令输出全身连续 token + 手部命令的策略（本文用 π0.5） |
| FK | Forward Kinematics | 前向运动学，用于在交互坐标系中对比人体与机器人代理手掌位姿 |
| ATH | Alibaba Token Hub | 阿里巴巴集团内部大模型与具身科研支持团队（作者致谢及隶属单位） |

## 为什么重要

1. **证明纯几何重定向远远不够（物理实验 0% → 90% 的直观反例）：** 不对齐时手掌向下偏移超 10 cm、纯第 0 轮运动学对齐在物理 G1 上也只能摸到箱边但 `S2 抬起 0/20`；加上控制器在环两轮残差校正把物理抓取拉到 **90%（S1 100% / S2 90%）**。
2. **揭示“因果状态重建”比常规直觉更致命的消融：** 消融试验中哪怕用真实图像与完美缩放轨迹，但若跳过 SONIC 解码器历史状态重置或在线回放状态采集（`w/o State Recon` / `Zero History`），物理 G1 在第 1 阶段 S1 即 `0/20` 全败——部署前必须同步对齐控制器历史特征分布。
3. **5.2× 的现场采集吞吐收益：** 单条 10 m 移动操作演示从真机遥操作的 **130 s**（录制 70 s + 复位 60 s）降至穿戴采样的 **25 s**（录制 15 s + 复位 10 s），一次性穿戴准备由 30 min 降到 5 min。

## 核心原理与机制

### 1. 双视角同步采集与动态引导反馈（§III-C, §III-D1）

- **硬件配置：** PICO 4 Ultra + 5 个腕/踝/腰追踪器输出 24 关节 SMPL 轨迹与离散握持/张开手部信号；双 GoPro Hero 13 安装于与 G1 匹配的 ~1.3 m 高度，分别负责近场下视（前 2 m 工作空间、`I^down`）与远距离水平前视（目标导航视野、`I^level`）。
- **实时动态防抑制提示：** PICO 动作实时流进 SONIC–MuJoCo 回放窗口，当动作幅度过小被控制器滤波抑制（例如小碎步、轻微抬脚踩踏板），采集者立即可视察觉并适度放大动作，避免无效录制。

### 2. 上半身尺度对齐与两轮控制器在环细化（§III-D2）

- **固定人手绝对参考目标：** 以规范身高 `η_H = 1.55 m` 的人尺度骨架 `M_H` 计算交互中心系（水平取骨盆、竖直取低脚底高度）手掌四掌指（non-thumb MCP）根均值目标 `p̂_e^H`；全局行走根平移与下肢参考完全保留以维持周期性步态。
- **G1 比例优化代理与 bounded 残差：** 构造拟合 G1 躯干四肢（身高 `η_ref = 1.25 m`）的拓扑代理 `M_G`，在肩锁/肩/肘关节点上优化有界角残差 `Δq_t = b ⊙ tanh(z_t)`（叠加零阶/一阶/二阶光滑正则化，保留原有脊柱与局部腕旋变化）。
- **Secant-Gain 两轮闭环校正（Eq. 10–11）：** 仅靠运动学忽略了 SONIC 控制器的动态跟踪缩水。系统经 SONIC–MuJoCo 实际重放记录实现末端 `y^(k)`，在滞后补偿（`±20` 帧速度对齐 + 21 帧 3 阶 Savitzky–Golay 滤波）后按对角割线响应增益 `κ_e^(k)` 反推补偿目标偏移 `c^(k+1)`（步长系数 `β=0.65`, 步上限 `ρ_s=0.08 m`, 累计上限 `ρ_c=0.12 m`），最多两轮迭代即剔除无法达标的序列。

### 3. 50 Hz 因果状态重建与纯人类训练（§III-B, §III-E）

- **严格动作前因果切片：** SONIC 控制在 `50 Hz` 解码时序是“先读取当前仿真实测本体及历史窗口 `H_t^G`，再输出全身关节”。因此回放每控制步记录 `s_t^G ∈ R^43`（29 身体关节 + 左右 7D 手状态）作 VLA 当前观测，并将同一控制 tick 编码器吐出的 **64D SONIC motion token** + 左右 **2×6D 手部指令**组成 **`a_t ∈ R^76`** 监督（50 步动作块，部署执行完完整 50 步再重新观测）。
- **双流 `π0.5` 微调：** 以 `PaliGemma-3B-PT-224` 初始化视觉—语言主干与动作专家，在 8×A800（global batch 256）训练 50k 步后直接上 G1 零样本部署，无真机演示或微调阶段。

## 项目流程图

```mermaid
flowchart TB
  Cap["穿戴采集: PICO 4 Ultra (5 追踪器) + 双 GoPro (~1.3m 下视+平视)"] -->|"实时流"| RT["SONIC-MuJoCo 实时回放 (提示采集者放大受抑动作)"]
  RT --> Kin["Round 0 尺度对齐: 人体 1.55m 目标 → G1 1.25m 代理 (肩肘有界优化)"]
  Kin --> Loop["Round 1~2 控制器在环迭代: 滞后补偿残差 + 割线增益更新 κ (最多2轮)"]
  Loop -->|"质量门过滤 (~90% 通过)"| Causal["50 Hz 因果重放重建: 43D 动作前本体状态 + 76D 目标 (64D token + 双手)"]
  Causal --> Train["纯人类数据 π0.5 微调 (PaliGemma-3B, 50k 步, 零真机数据)"]
  Train --> G1["Unitree G1 零样本真机部署 (SONIC 50 Hz 实时解码)"]
```

## 源码运行时序图

以下时序依据官方仓库 [`LambdaHumanoid/EgoAlign @ ea459eb`](https://github.com/LambdaHumanoid/EgoAlign)（Apache-2.0）梳理核心 CLI 调度与数据构建入口（`egoalign/__main__.py`、`scripts/human_data/run_endpoint_retarget_dataset.py`、`egoalign/palm_alignment.py` 与 `tools/run_sim_replay.sh`）：

```mermaid
sequenceDiagram
  participant CLI as "python -m egoalign (__main__.py)"
  participant Stage as "stage-a / stage-c (processing)"
  participant Align as "run_endpoint_retarget_dataset.py"
  participant IKOpt as "egoalign/palm_alignment.py (pose_ik)"
  participant Sim as "tools/run_sim_replay.sh (SONIC-MuJoCo)"
  participant Exp as "egoalign/datasets/exporter.py"

  CLI->>Stage: stage-a / stage-c 将原始 PICO+GoPro LeRobot 数据转为 SMPL 候选格式
  CLI->>Align: endpoint-align (--endpoint-parts hands --hand-endpoint-side both)
  Align->>IKOpt: Round 0 构造 G1 代理骨架并使用 Adam 求解 bounded arm IK (Eq. 9)
  loop Round k = 0, 1 (最多 2 轮闭环细化)
    Align->>Sim: 调用 SONIC-MuJoCo 50 Hz 仿真重放得到实际末端与轨迹
    Sim-->>IKOpt: 返回 realized 末端坐标并计算 0.24s 滞后补偿残差 (Savitzky-Golay)
    IKOpt-->>Align: 更新 secant gain κ 并重解 compensated 姿态目标
  end
  Align->>Exp: 通过质量审计后因果重放导出 43D pre-action state + 76D action dataset
```

## 评测与实验证据

### 1. G1 真机零样本闭环测试与全套消融（arXiv:2609.38046v3 Table II，20 trials/组）

| 任务 / 子任务 | 协议设置 | 关键对比变体 | Stage Score | 全程成功率（Full Suc.） | S1 / S2 分阶段亮点 |
|---|---|---|---|---|---|
| **长程篮筐搬运 (~10 m)** | Direct | **Aligned (ours)** | **82.5** | **65%** | **S1 100% / S2 90% / S3 75%** |
| 长程篮筐搬运 | Direct | w/o Nav. data（去 100 条持篮导航） | 83.8 | 65% | — |
| 长程篮筐搬运 | Direct | NoAlign（无对齐） | 0.0 | **0%** | S1 0% / S2 0% |
| 长程篮筐搬运 | Direct | Kinematic Only（仅 Round 0） | — | — | S1 50% / **S2 0%** |
| 长程篮筐搬运 | Direct | w/o State Recon / Zero History | 0.0 / 0.0 | **0% / 0%** | S1 0% / 0% |
| **长程篮筐搬运** | Multi-seen (P1–P5) | Aligned / w/o Nav. data | **71.3** / 67.5 | **40%** / 20% | S2 搬起 90%，多位置缺导航减半 |
| **长程篮筐搬运** | Multi-unseen (U1–U5, 偏移 0.5 m) | Aligned / w/o Nav. data | **75.0** / 68.8 | **40%** / 30% | 未见与已见位置泛化接近 |
| **独立导航 (~5 m)** | Direct / Multi-seen / Multi-unseen | **Dual-view (ours)** | 72.5 / 77.5 / 75.0 | **65% / 70% / 65%** | 下视-only 在 Multi 跌至 45%/35% |
| **独立脚踩踏板 (开盖)** | Multi-seen / Multi-unseen | **Ours** | 80.0 / 78.3 | **60% / 60%** | S1 60% / S2 100% |

### 2. 右手掌滞后补偿误差轨迹对齐（§IV-D4，20 帧/40 步重采样分析）

- **闭环延迟补偿误差（lag-compensated macro mean）：** NoAlign **`14.27 cm`** → Round 0（纯运动学）`6.48 cm` → Round 1 `3.60 cm` → **Round 2 `1.65 cm`**（在运动学对齐基础上再降 **74.5%**；GMR–SONIC 基线为 `14.17 cm` 且真机 S1 `0/20`）。
- **无滞后补偿同拍误差：** NoAlign `14.43 cm` → Round 0 `7.14 cm` → Round 1 `4.76 cm` → Round 2 `3.59 cm`（GMR–SONIC `14.09 cm`）。

## 与其他工作的对比

- **对比无对齐 / 纯运动学对齐与 GMR–SONIC 基线**：在 G1 长程篮筐搬运（Direct）中，`Aligned` 取得 **82.5** Stage Score 与 **65%** 全程成功率，而 `NoAlign`、去状态重建及零历史均为 **0%**，`Kinematic Only` 仅达 S1 50% / S2 0%；右手掌滞后补偿误差由 `NoAlign` 的 `14.27 cm` 与 `GMR–SONIC` 的 `14.17 cm` 降至 Round 2 的 **`1.65 cm`**。
- **对比单视角与无导航数据变体**：独立导航中双视角方案全程成功率 **65%–70%**，优于仅下视基线（Multi 跌至 35%–45%）；多位置长程搬运中去除 100 条持篮导航数据会使全程成功率由 **40%** 降为 **20%**。

## 工程实践与开源状态

- **已开源内容（Apache-2.0，[`LambdaHumanoid/EgoAlign @ ea459eb`](https://github.com/LambdaHumanoid/EgoAlign)）：**
  - 完整公开双视角人体数据转换（`stage-a`/`stage-c`）、上身运动学适配与 SONIC–MuJoCo 两轮迭代细化代码（支持 `endpoint-align` 与 `replay-only`，2026-10-15 新增 `--alignment-method palm` 可选保手掌朝向模式）、`calibration` / `audit` 质量检查以及完整导出 **43D states + 76D actions** 的管线，并附带 `examples/data/basket/` 篮筐搬运真实样本。
- **未公开/外部依赖边界：**
  - **VLA 训练配方当前未内置在仓：** README Checklist 中 VLA 训练（`[ ] VLA training recipes`）仍未勾选，明确引导参考 `OpenPI` 复现 `π0.5` 微调；
  - 运行仿真回放需按文档另配 **SONIC（NVlabs/GR00T-WholeBodyControl）** 与 G1 / BrainCo 模型资产，完整规模原始人类数据亦未全量释出。

## 局限与风险

1. **残差精度与高精接触限制（§V 原文讨论）：** 两轮细化后滞后补偿平均误差仍为 `1.65 cm`，适合踩踏板（大接触区）和篮筐抓握等**轻载、高容错**操作；更高精密指尖交互需进一步细化。
2. **回放不建模任务物体接触动力学：** SONIC–MuJoCo 回放仅建模地面接触并在搬运时手掌施加固定 200 g 空篮向下载荷近似，未模拟刚体/柔体碰撞反作用力。
3. **运输过程中大角度转向漂移导致多位置掉率：** Multi-seen/unseen 中 S2 抓取成功率高达 **90%**，但后续边走边转向阶段误差积累使最终完整放桌（S4）跌至 **40%**；且多视角必须保留远距离平视相机（去掉平视直降 25–30 个百分点）。
4. **强耦合 SONIC 接口与滞后假设：** 切换底层 WBC 控制器时需重测状态历史格式、0.24 s（12 tick）延迟分布与割线增益参数。

## 结论

EgoAlign 从人体与人形机器人在**身材比例、控制器物理响应、状态历史缺席**三大核心断裂带切入，在无任何物理 G1 遥操作示范前提下证明“动力学反馈采集 + 控制器在环迭代细化 + 因果状态重建”即可零样本跑通 10 米移动搬运与脚踩操作。

- **做无机器人采集时的必要检查清单：** 切勿仅做 SMPL/URDF 离线纯运动学重定向（本文 Round 0 抓起率 0%），务必接入真部署 WBC 的仿真回放闭环残差校正及严格同拍状态重建。
- **多任务硬件视角建议：** 长程移动操作标配“下视近场手部视野 + 水平远距目标视野”，单下视视角会导致多目标位寻路崩跌。
- **复现路线指引：** 数据构造管线可直接复用开源 `LambdaHumanoid/EgoAlign`，下阶段策略训练配合 `OpenPI` 加载 43D+76D 数据集自行微调 `π0.5`。

## 关联页面

- [阿里巴巴（Alibaba）](./alibaba.md) — 所属公司研发全景（阿里巴巴集团 ATH 团队路线）
- [λ0（HumanVerse / Ego Pretraining）](./paper-lambda0-egocentric-human-pretraining.md) — 阿里集团 ATH 同团队另一项第一人称人类预训练工作
- [Loco-Manipulation](../tasks/loco-manipulation.md) — 任务地图、数据入口路线与相关工作索引
- [Imitation Learning](../methods/imitation-learning.md) — 人类示范如何成为机器人策略监督
- [Vision-Language-Action](../methods/vla.md) — 只用适配后的人体示范微调 VLA
- [Whole-Body Control](../concepts/whole-body-control.md) — SONIC 的连续全身动作执行接口
- [Motion Retargeting](../concepts/motion-retargeting.md) — 人体轨迹尺度与执行误差适配
- [HALOMI](./paper-halomi-humanoid-loco-manipulation.md) — 人类无机器人示范的移动操作对照
- [HuMI](./paper-notebook-humanoid-manipulation-interface.md) — robot-free UMI 示范接口对照
- [Unitree G1](./unitree-g1.md) — 真机评测平台

## 参考来源

- [EgoAlign 论文归档](../../sources/papers/egoalign_arxiv_2609_38046.md) — `arXiv:2609.38046v3` 全文与实验细节核对
- [EgoAlign 官方项目页](../../sources/sites/egoalign-project.md) · [官方仓库与开源状态](../../sources/repos/egoalign.md)（`LambdaHumanoid/EgoAlign @ ea459eb`）
- 官方入口：[arXiv:2609.38046](https://arxiv.org/abs/2609.38046) · [项目页](https://lambdahumanoid.github.io/EgoAlign/) · [GitHub 仓库](https://github.com/LambdaHumanoid/EgoAlign)

## 推荐继续阅读

- [arXiv:2609.38046v3 HTML 全文](https://arxiv.org/html/2609.38046v3) — 查看 §III-D2 割线增益更新与 §IV-D 全套物理消融分析
- [EgoAlign Processing 文档](https://github.com/LambdaHumanoid/EgoAlign/blob/main/docs/PROCESSING.md) — 上手运行 `endpoint-align` 与导出 43D+76D 数据契约
