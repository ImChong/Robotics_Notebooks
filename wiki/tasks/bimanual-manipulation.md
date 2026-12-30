---
type: task
tags: [manipulation, bimanual, humanoid, dual-arm, whole-body, imitation-learning, teleoperation]
status: complete
updated: 2026-12-30
summary: "双臂协调操作（Bimanual Manipulation）要求两只手臂在力学和时序上协同完成单臂无法完成的任务，是人形机器人操作能力的核心挑战之一。"
sources:
  - ../../sources/papers/flash_aloha_icra2026.md
  - ../../sources/papers/flowdpg_arxiv_2606_22303.md
  - ../../sources/papers/imitation_learning.md
  - ../../sources/papers/autointervene_arxiv_2608_07065.md
  - ../../sources/papers/nestdex_arxiv_2608_13362.md
  - ../../sources/papers/dexroam_arxiv_2609_35761.md
original:
  - ../../sources/papers/aloha_act_reading_arxiv_2304_13705_reading_teleop.md
related:
  - ../entities/paper-raiden-bimanual-toolkit.md
  - ../entities/paper-flash-aloha.md
  - ../entities/paper-flowdpg.md
  - ./manipulation.md
  - ../entities/paper-autointervene.md
  - ../entities/paper-nestdex.md
  - ../entities/paper-dexroam-mobile-bimanual-manipulation.md
  - ../entities/paper-m3-modality-masking.md
  - ../entities/paper-partialbigrasp.md
  - ../entities/lw-benchhub-tour.md
  - ../entities/paper-sai-sequential-asymmetric-imitation.md
  - ../entities/paper-zeno-1-collaborative-intelligence.md
  - ./loco-manipulation.md
  - ../concepts/whole-body-control.md
  - ../concepts/whole-body-coordination.md
  - ./teleoperation.md
---

# Bimanual Manipulation（双臂协调操作）

**双臂协调操作（Bimanual Manipulation）**：同时使用两只手臂协同完成一个任务，两臂之间存在物理或时序上的依赖关系——典型任务包括双手递接、拧瓶盖、折叠衣服、组装零件。单臂独立控制无法完成这类任务。

## 一句话定义

双臂操作不是"两个单臂任务的叠加"，而是两臂之间存在**刚性耦合（共同操持物体）**或**协调约束（时序配合）**的整体任务，需要将两臂建模为一个统一系统来规划和控制。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Manipulation | Robot Manipulation | 抓取、移动、操作物体的任务总称 |
| ACT | Action Chunking Transformer | 预测动作块的序列模型架构，常与 ALOHA 配套 |
| MoCap | Motion Capture | 动作捕捉，参考动作与演示数据的主要来源 |
| IL | Imitation Learning | 从专家演示学习策略，奖励难定义时的主路线 |
| VAE | Variational Autoencoder | 变分自编码器，学习隐变量生成表示 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制基础设施 |
| TSID | Task-Space Inverse Dynamics | 任务空间逆动力学求解关节力矩的 WBC 实现 |
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略的范式 |
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |
| VLA | Vision-Language-Action | 视觉-语言-动作多模态基础策略方向 |
| Loco-Manip | Loco-Manipulation | 行走与操作动力学耦合的全身任务 |
| AI | Artificial Intelligence | 人工智能 |

## 为什么重要

人类日常操作任务中，约 70% 需要双手协作：

- 开瓶盖（一手固定，一手旋转）
- 折叠衣物（两手协同对折）
- 端盘子（双手平衡托举）
- 组装 IKEA 家具（一手固定，一手拧螺丝）
- 打包装箱（双手压住箱盖，同时封胶带）

人形机器人的设计初衷就是替代人类完成这类任务，因此双臂操作能力直接决定了人形机器人在实际场景中的可用性。

目前单臂操作（pick-and-place）已相对成熟（ACT、Diffusion Policy 等方法成功率较高），但双臂操作仍是开放挑战：数据采集难、约束建模复杂、策略泛化差。**[aloha](../entities/aloha.md)** 硬件与 **[robotwin](../entities/robotwin.md)** 仿真平台的出现，极大地推动了该领域的数据规模化。

## 关键挑战

### 1. 双臂闭链约束（Closed-Loop Kinematics）

当两臂同时操持同一物体时，两个末端执行器和物体之间形成**闭合运动链**：

$${}^A T_{obj} \cdot {}^{obj} T_B = {}^A T_B$$

其中 ${}^A T_{obj}$ 是左臂末端到物体的变换，${}^{obj} T_B$ 是物体到右臂末端的变换。这个等式约束两臂不能独立运动——任何一臂的移动都必须由另一臂补偿，否则物体被拉扯变形（或损坏）。

处理这个约束的方式：
- **主从控制（Leader-Follower）**：一臂（主）设定轨迹，另一臂（从）用约束计算随动轨迹
- **混合力/位置控制（Hybrid Force-Position）**：一臂位置控制主导运动，另一臂力控制维持抓持力
- **虚拟物体坐标（Virtual Object Frame）**：以物体坐标系为参考，统一规划两臂在物体空间中的运动

### 2. 内力（Internal Force）管理

即使两臂末端位置满足约束，两臂也可能对物体施加相互抵消的"内力"（internal wrench）。内力不产生净运动，但会造成物体变形、抓持不稳，甚至损坏被操作物。

理想情况：内力最小化（通过优化抓持力分配）
实际情况：内力的测量和控制需要精确的力/力矩传感器

### 3. 协调时序与同步

许多双臂任务要求精确的时序协调，而非同时动作：
- 折叠毛巾：一手翻折，另一手固定，交替进行
- 拧瓶盖：一手的旋转速度必须与另一手的抓紧力同步

学习这类时序依赖关系需要能够捕捉**跨臂时间相关性**的模型架构（如双头 Transformer 或对称 diffusion policy）。

### 4. 数据采集的固有难度

双臂遥操作（bimanual teleoperation）是目前主要的数据来源，但：
- **双手 VR 手套/外骨骼**：设备昂贵，标定复杂，延迟和人因误差累积
- **ALOHA 式双手领导者机器人**：成本低但操作精度受限，依赖操作员技能
- **单机器人遥操作双臂**：认知负载高，人难以自然协调双手
- **MoCap 数据迁移**：运动重定向（motion retargeting）到机器人双臂仍是研究课题

### 5. 策略架构的设计挑战

双臂操作的策略需要处理：
- **高维动作空间**：双臂动作空间维度是单臂的两倍（通常 12~28 维）
- **跨臂依赖**：两臂动作不独立，需要建模它们之间的相互依赖
- **多模态动作分布**：同一任务可以有多种双手配合方式（无唯一最优）

## 常见方法路线

```mermaid
flowchart LR
  O["双臂关节状态 + 多视角图像 / 点云"] --> A["路线 A: 模仿学习 IL<br/>(ACT / Diffusion Policy)"]
  O --> B["路线 B: 任务空间协同规划<br/>(闭链几何与虚拟物体坐标)"]
  A --> J["14+ 维双臂协同动作块"]
  B --> W["TSID / WBC 内力最小化"]
  W --> F["底层混合力-位与阻抗控制"]
  J --> F
  F --> E["双手闭链协同执行与反馈"]
```

### 路线 A：模仿学习（IL）

**ACT（Action Chunked Transformers）**（Zhao et al., 2023）是目前双臂操作的主流基线：
- 双臂关节状态 + 视觉输入 → Transformer → 动作序列（action chunk）
- 使用 Conditional VAE（CVAE）处理多模态演示数据
- 在 ALOHA 双臂平台上验证，成功率显著优于单步预测方法

**Diffusion Policy（双臂版）**：
- 双臂动作联合建模为扩散过程，自然捕捉多模态分布
- 适合对称或周期性双臂任务

### 路线 B：WBC + 任务空间规划

适合需要精确力控制的工业任务：
- 上层：规划双臂在任务空间的协调运动轨迹（考虑闭链约束）
- 中层：TSID/WBC 将任务空间轨迹转化为关节力矩，同时处理内力优化
- 下层：力/阻抗控制维持接触

**优势**：动力学一致，可精确控制内力
**劣势**：需要精确建模，对未知物体泛化差

### 路线 C：端到端 RL

从仿真中训练双臂 RL 策略：
- 奖励设计极为困难（如何量化"协调"？）
- 真实物体接触建模在仿真中不准确，sim2real gap 严重
- 目前主要在玩具任务（如双臂接球、双臂开门）上有结果

### 近期代表工作

| 工作 | 方法 | 平台 | 关键贡献 |
|------|------|------|---------|
| ALOHA / ACT（2023） | IL + CVAE | ALOHA 双臂 | 定义了双臂 IL 的基线范式 |
| Mobile ALOHA（2024） | IL + 移动底盘 | ALOHA + 底盘 | 双臂 + 移动的融合 |
| π₀（2024） | VLA + Flow Matching | 人形/桌面 | 统一 loco-manip 的双臂策略 |
| GELLO（2023） | 低成本遥操作 | 各类机械臂 | 降低双臂数据采集门槛 |
| HandUMI（2026） | 无机器人示教 + 重定向 | 平行夹爪双臂（PiPER / OpenArm / TRLC-DK1 / YAM 等） | 一次采集、多臂复用；换 tip 即开录；LeRobot v3 + 内置 QA；见 [HandUMI](../entities/handumi.md) |
| HiFi-UMI-2K（2026） | 高保真无机器人双臂 UMI | 真机双臂部署评测 | 公开 **2000 h**；zero-robot 后训练对齐 teleop；见 [HiFi-UMI](../entities/paper-hifi-umi.md) |
| MEVION（2026） | Leader–Follower + ACT | 四条 6-DoF 臂 | 约 $14k 的开源高力高速采集系统；见 [MEVION](../entities/paper-mevion.md) |
| Transformer Transformer（2026） | DiT 共设计 + 跨具身控制 | 轮式双臂 / ALOHA2 | 按洗碗/抛布运动优化完整机体；见 [实体页](../entities/paper-transformer-transformer.md) |
| LW BENCHHUB TOUR（2026） | SmolVLA 闭环评测 + 自过滤飞轮 | 仿真 DoublePiper-Abs | 厨房 PnP 基线 40%；cuRobo 闸门滤场景；见 [实体](../entities/lw-benchhub-tour.md) |
| DexRoam（CoRL 2026） | 第一视角全身人类示教 + 三阶段人机对齐 | 移动双臂真机 | 人类与机器人示教联合训练；见 [论文实体](../entities/paper-dexroam-mobile-bimanual-manipulation.md) |

- [真机双臂灵巧抓取](../entities/paper-real-bi-dex-grasp.md) — 单视角点云 + DDPM 关节配置 + 力细化（IROS 2026；已开源）
- [PartialBiGrasp](../entities/paper-partialbigrasp.md) — 局部点云隐式补几何 + 力闭合双臂抓取对（arXiv:2608.19188；架构仓部分开源）

## 与 Loco-Manipulation 的区别

| 维度 | 双臂操作（Bimanual） | 移动操作（Loco-Manip） |
|------|-------------------|--------------------|
| 底盘 | 固定或移动底盘 | 必须移动（行走） |
| 核心挑战 | 双臂协调约束 / 内力 | 全身协调 / 行走稳定性 |
| 数据采集 | 双臂遥操作 | 全身动作捕获 |
| 控制复杂度 | 双臂耦合 | 腿+臂耦合（更高） |
| 当前成熟度 | 有较多研究基线 | 仍是前沿开放问题 |

双臂操作是 loco-manipulation 的子集：一旦机器人开始行走，双臂操作的所有挑战都会叠加上行走稳定性的额外复杂度。

## 核心原理

双臂操作的主流学习路线可归结为：把两臂 14 维绝对关节位置作为统一动作空间，用动作分块降低复合误差，用 CVAE 吸收人类示范的随机性（依据 ALOHA/ACT 原文，见 [通读归档](../../sources/papers/aloha_act_reading_arxiv_2304_13705_reading_teleop.md)）：

- **关节空间主从映射**：操作员反向驱动主臂、从臂关节同步，绕开 6-DoF 臂在奇异点附近 IK 常失败的问题，带宽高、延迟低。
- **动作分块**：每 k 步观测一次并输出 k 步动作（原文 k=100），有效时域缩小 k 倍；原文消融中分块大小从 1 增至 100，平均成功率 1%→44%。
- **CVAE**：人类示范下去掉 CVAE 成功率 35.3%→2%，脚本示范下几乎无差别。
- 闭链约束与内力管理（见上文「关键挑战」）在纯 IL 路线中由示范隐式满足，推断：对需显式控内力的任务仍需 WBC 路线补充。

## 工程实践

- 数据：ALOHA 原文每任务约 50 条示范（约 10–20 分钟），遥操作与记录均 50 Hz；5 Hz 相比 50 Hz 遥操作耗时增加 62%，说明遥操作频率直接影响数据质量。
- 观测：2 腕部 + 前 + 顶共 4 路相机，ResNet18 特征 + Transformer，约 80M 参数，推理约 0.01 s。
- 硬件选型：整套 <2 万美元，用平行夹爪而非灵巧手以控成本与维护。
- 部署建议（推断）：先在单任务小数据上验证分块大小与时间集成，再考虑扩展到移动底盘或 VLA。

## 局限

- 硬件上做不了需多指协同（儿童锁药瓶）、大力矩（拧开密封水瓶）、需指甲（开易拉罐）的任务（ALOHA 原文局限）。
- 学习上拆糖纸（10 次 0 成功）、Thread Velcro（20%）等感知与精度要求高的任务仍弱；原文每任务从头训练，不含跨任务泛化。
- 本页方法对比以 ALOHA/ACT 一手原文为据，其余工作（Mobile ALOHA、π₀ 等）仅为索引性介绍，未逐一通读原文。

## 评价指标

- **任务成功率**：完成整个双臂任务的比率（而非单臂子步骤）
- **操作精度**：末端位置误差、物体损坏率
- **协调性**：两臂时序一致性、内力大小
- **泛化能力**：对新物体、新摆放位置的适应率
- **数据效率**：完成任务所需演示数量

## Flash ALOHA：近人速动觉示教的双臂操作案例

[Flash ALOHA](../entities/paper-flash-aloha.md)（斯坦福，ICRA 2026）是双臂**高速示范数据质量**的实例：直接手持可反驱机械臂采集关节编码器位置，配合训练/推理一致的几何手部遮罩和 ACT 动作块的 Sigmoid 平滑，以各任务 50 条示范在五项特定任务取得 80%–100% 成功率。遥控器装电池的作者报告耗时为 5.70 s，对照主从遥操作 17.87 s；不能将这一差距全归因于 ACT 或只归因于后处理（[论文数据归档](../../sources/papers/flash_aloha_icra2026.md)）。

## FlowDPG：双臂长流程中的离线到在线强化学习

[FlowDPG（CoRL 2026）](../entities/paper-flowdpg.md) 用单步 Critic 梯度蒸馏优化 Flow Matching 策略，在两台 Franka 机械臂的 AirPods 八阶段装配上使整任务成功率由 BC 64% 升至离线 88%、在线 92%；YAM 双臂炒蛋的 85.8% 是十四阶段离线 rubric，**不是整任务成功率**。SARM 进度奖励与真机在线轨迹支持失败恢复，推理仍为多步 ODE（[原文](../../sources/papers/flowdpg_arxiv_2606_22303.md)）。目前项目页未列可核实官方源码。

## 关联系统/方法

- [Look Ahead Together](../entities/paper-look-ahead-together.md)：共享未来3D预测指导独立动作专家，冻结Brain后仍需适配新专家；记录通信负载与重规划期限。

- [BAVO-Bench](../entities/paper-bavo-bench.md)：在交接、叠块等操作中插入外部遮挡，将相机运动恢复的可见性与最终操作成功分开评分。

- [Manipulation](./manipulation.md) — 双臂操作的理论基础
- [Loco-Manipulation](./loco-manipulation.md) — 双臂操作 + 移动的扩展
- [Whole-Body Control](../concepts/whole-body-control.md) — 处理双臂闭链约束的控制框架
- [Whole-Body Coordination](../concepts/whole-body-coordination.md) — 多肢体协调的概念框架
- [Teleoperation](./teleoperation.md) — 双臂数据采集的主要手段
- [UME-EXO（论文实体）](../entities/paper-ume-exo.md) — 外骨骼力矩反馈双臂示教与冰箱开门/递接等柔顺任务
- [Contact-Rich Manipulation](../concepts/contact-rich-manipulation.md) — 双臂操作大量涉及接触丰富型场景（组装、插拔、折叠）
- [Action Chunking](../methods/action-chunking.md) — 双臂协调常依赖动作块输出保持短时同步
- [ALOHA](../entities/aloha.md) — 开源双臂遥操作硬件标准
- [RoboTwin 2.0](../entities/robotwin.md) — 双臂自动化数据生成与仿真平台
- [Transformer Transformer](../entities/paper-transformer-transformer.md) — 运动条件双臂机体共设计（洗碗 / ALOHA 抛布）
- [CLIFT](../entities/paper-clift-closed-loop-iterative-finetuning.md) — G1 人形双臂交接等接触丰富任务的部署期闭环改进（53%→96%）
- [AutoIntervene](../entities/paper-autointervene.md) — action-chunking 双臂策略的校准自动接管与针对性干预数据（arXiv:2608.07065）
- [NestDex](../entities/paper-nestdex.md) — 双臂 Toast / Binder 用 clutch copilot 采长程灵巧示范（arXiv:2608.13362）
- [DexRoam](../entities/paper-dexroam-mobile-bimanual-manipulation.md) — Quest 3 + 头戴 ZED Mini 采集第一视角全身示教（无需环境相机/外部标记），经具身、动作语义、任务进度三阶段对齐后与机器人示教联合训练；五项真机任务平均 SR：GR00T N1.7 29%→56%、π0.5 32%→57%（arXiv:2609.35761）
- [M3](../entities/paper-m3-modality-masking.md) — 训练期模态遮蔽稳住查询式双臂 VLA（arXiv:2608.22419；未开源）
- [LW BENCHHUB TOUR](../entities/lw-benchhub-tour.md) — 仿真双臂 Piper 厨房 PnP：EnvHub 闭环、cuRobo 可达性闸门与自过滤数据飞轮
- [SAI](../entities/paper-sai-sequential-asymmetric-imitation.md) — 双移动操作臂物理耦合：单遥操作三阶段模仿课程（arXiv:2606.16490；代码待发布）
- [Zeno-1](../entities/paper-zeno-1-collaborative-intelligence.md) — 3B 去中心化协作基础模型；CPI + 持久记忆 + 预测内省（Zeno AI 技术报告；权重待发布）
- [LiMA](../entities/paper-lima-async-dual-system-wam.md) — 异步双系统 WAM：长 horizon Dreamer + 高频 Refiner；六双臂灵巧任务 CoRL 2026（arXiv:2609.28431）

- [HABIT](../entities/paper-habit-human-aware-manipulation.md)：同场人机双臂示范，以及让行、协作和手势评测。

## 参考来源

- Zhao et al., *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware* (RSS, 2023) — ALOHA + ACT 奠基工作
- Fu et al., *Mobile ALOHA* (2024) — 移动双臂操作
- [Embodied-AI-Guide](../../sources/repos/embodied-ai-guide.md) — 具身智能能力栈与硬件选型
- [sources/papers/imitation_learning.md](../../sources/papers/imitation_learning.md) — ACT / ALOHA / Diffusion Policy 摘要
- [Transformer Transformer 论文摘录](../../sources/papers/transformer_transformer_arxiv_2607_25798.md) — 轮式双臂洗碗共设计与 ALOHA2 真机

## 推荐继续阅读

- Zhao et al., [*ACT: Action Chunked Transformers*](https://arxiv.org/abs/2304.13705)
- [ALOHA](https://tonyzhaozh.github.io/aloha/) — 低成本双臂遥操作平台
- [Whole-Body Coordination](../concepts/whole-body-coordination.md)
- [Query：接触丰富操作实践指南](../queries/contact-rich-manipulation-guide.md) — 双臂装配与内力协调的实践排障思路

## 一句话记忆

> 双臂操作的核心不是"两个手各做各的"，而是建模两臂之间的物理耦合和时序协调约束，用统一框架让两只手真正"合作"而非"各自为政"。

- [Raiden 2.0](../entities/paper-raiden-bimanual-toolkit.md)：双 YAM 采集与配对初始条件评测。
