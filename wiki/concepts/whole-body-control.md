---
type: concept
tags: [control, wbc, humanoid, optimization]
status: complete
updated: 2026-12-23
related:
  - ../entities/cartwheel-control.md
  - ../entities/paper-throwing-tight-spiral-football.md
  - ../entities/paper-dkwbc.md
  - ../entities/paper-humanoid-touch-dream.md
  - ../entities/embodied-interview-qa.md
  - ../tasks/locomotion.md
  - ../methods/imitation-learning.md
  - ../comparisons/wbc-vs-rl.md
  - ../comparisons/humanoid-wbc-open-source-12-2026.md
  - ./sim2real.md
  - ./contact-estimation.md
  - ./foundation-policy.md
  - ../entities/gemini-robotics.md
  - ../entities/paper-behavior-foundation-model-humanoid.md
  - ./behavior-foundation-model.md
  - ../formalizations/lie-group-rigid-body-motions.md
  - ../formalizations/robot-jacobian.md
  - ../formalizations/se3-representation.md
  - ../queries/when-to-use-wbc-vs-rl.md
  - ./null-space-control.md
  - ../entities/paper-g1-confined-space-wbp.md
  - ../entities/paper-notebook-embodiment-aware-generalist-specialist-distillat.md
  - ../entities/paper-rigid-soft-hybrid-link-humanoid.md
original:
  - ../../sources/papers/sentis_khatib_icra_2006_wbc_framework_reading_wbc.md
summary: "WBC（全身控制）通常写成 QP / hierarchical QP：在全身动力学与任务优先级约束下统一求解关节力矩。"
---

# Whole-Body Control (WBC，全身控制)

**全身控制**：对人形机器人等复杂系统，同时协调多个肢体/关节完成全身任务的控制方法。

## 一句话定义

不单独控制每个关节，而是把整个身体当成一个整体来协调控制。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WBC | Whole-Body Control | 在全身动力学与任务约束下统一分配关节力矩/加速度 |
| QP | Quadratic Programming | 将 WBC 写成二次规划的标准形式 |
| HQP | Hierarchical Quadratic Programming | 分层 QP，按优先级堆叠任务与约束 |
| CoM | Center of Mass | 质心轨迹与平衡任务的核心状态量 |
| DoF | Degrees of Freedom | 人形通常 30+ 关节，需全身协调而非逐关节控制 |
| TSID | Task-Space Inverse Dynamics | 任务空间逆动力学，常与 WBC 分层组合 |

## 为什么重要

人形机器人的特点：

- 30+ 自由度
- 多个末端执行器（手、脚）
- 浮动基（身体位置和朝向不可控）
- 必须保持平衡

传统独立关节控制的局限：

- 各关节互相耦合，单独优化会冲突
- 没有全身协调意识
- 难以处理接触切换和约束

WBC 的优势：

- 通过优化或 hierarchical control 实现全身协调
- 能同时处理接触力、平衡、末端执行器任务
- 自然处理多接触场景

## 核心框架

### 典型分层执行流程

```mermaid
flowchart TD
  TS[任务空间控制器<br/>末端轨迹 / 力 / 平衡目标]
  QP[全身 QP 或 HQP<br/>关节加速度或力矩分配]
  DRV[电机驱动<br/>阻抗 / PD / 电流环]

  TS --> QP --> DRV
```

### 1. Hierarchical WBC
多层结构：

```
任务空间控制器（末端执行器轨迹）
        ↓
全身QP优化（关节力矩分配）
        ↓
电机驱动
```

代表：Whole-Body Impedance / TSID (Task Space Inverse Dynamics)

### 2. Optimization-based WBC
用 QP 或非线性优化直接求解：

- 给定任务目标（末端位置/姿态/力）
- 满足约束（关节限位、接触力、力矩平衡）
- 最小化某个代价函数

代表框架：Openuhan / tsid / exotica

### 3. Learning-based & Generative WBC
用 RL 或 IL 学习全身策略，或利用生成模型直接产生全身参考轨迹。

代表：DeepMimic, ASE, CALM, MimicKit, [MotionBricks](../methods/motionbricks.md) (Generative Backbone)，以及 **行为基础模型（BFM）** 谱系——见 [Behavior Foundation Model 概念页](./behavior-foundation-model.md)（综述 taxonomy + [awesome-bfm-papers](https://github.com/friedrichyuan/awesome-bfm-papers)）；单篇深读见把多种 mode 抽到 **位级掩码 + CVAE** 的 [BFM 论文实体](../entities/paper-behavior-foundation-model-humanoid.md)，以及把 BFM tracker 与 **闭环 AR 运动规划** 集成的 [ReactiveBFM](../entities/paper-reactivebfm.md)（arXiv:2606.30362，G1 真机 reactive WBC）。学习型 **解耦 WBC**（下肢 RL + 上肢默认/IK）的可运行开源样本见 [HTD 解耦 WBC](../entities/paper-humanoid-touch-dream.md)（Isaac Lab 单 GPU、G1 零样本）与 [GR00T-WholeBodyControl](../entities/gr00t-wholebodycontrol.md)。

### 2026 年开源技术栈的位置

[2026 人形 WBC 12 项技术路线对照](../comparisons/humanoid-wbc-open-source-12-2026.md) 将 5 个全身跟踪/训练系统、3 个多模态/无监督技能系统与 4 个遥操作/移动操作系统对齐，分别回答「参考动作从哪里来、策略如何学、如何和任务级模型衔接」；其 WBC 为广义学习式全身控制生态，**不能与上文 QP/HQP 显式约束求解混为一谈**。这篇综述复用既有 12 个项目节点，详细复现与实验数值仍回到原始论文/源码。

## 最小代码骨架

这段代码不是完整 WBC，而是 WBC 最核心的味道：
- 把多个任务写成误差项
- 在同一个 QP 里一起求一个关节加速度 / 力矩解
- 再把解交给底层执行器

```python
import numpy as np

# 关节加速度变量 qdd，示例只写成最小二乘形式
J_com = np.array([[1.0, 0.0], [0.0, 1.0]])
J_foot = np.array([[1.0, -1.0]])
acc_com_des = np.array([0.0, 0.2])
acc_foot_des = np.array([0.0])

A = np.vstack([J_com, J_foot])
b = np.concatenate([acc_com_des, acc_foot_des])

qdd_star, *_ = np.linalg.lstsq(A, b, rcond=None)
print("joint acceleration command:", qdd_star)
```

真实 WBC 会再加入：
- 动力学等式约束
- 接触力变量
- 摩擦锥、力矩限位、任务优先级
- 从 `qdd` 到 `tau` 的映射

### 新增论文：解析跟踪与学习平衡的解耦

- [DKWBC（arXiv:2611.09605）](../entities/paper-dkwbc.md) 在 G1 上结合浮基逆动力学前馈、关节 PD 反馈与 RL 直接力矩残差。其核心是把**运动跟踪**交给名义动力学、把**接触/载荷下的平衡**交给学习残差；与 [ForPC](../entities/paper-forpc-cart-pushing.md) 的推车任务残差、[STEP](../entities/paper-step-spatiotemporal-humanoid-locomotion.md) 的深度感知运动互补，评测不可直接横比。

## 核心原理

经典 WBC（Sentis & Khatib, ICRA 2006，已通读）的骨架：

- **浮基模型**：以 6 个无驱动虚拟自由度描述基座，任务运动学相对浮基定义，使全身关节统一参与。
- **三层优先级**：约束（接触、关节限位、避碰）> 操作任务（手/脚/质心）> 姿态（利用剩余冗余）；任务投影到上层零空间，$\Gamma=\Gamma_c+N_c^T(\Gamma_t+N_t^T\Gamma_p)$。
- **算子空间力控 + 阻抗**：$\Gamma=J^T F$，带约束惯量 $\Lambda_{t|c}$ 使任务解耦，可套阻抗或混合位置/力律。
- **可行性监测**：任务在约束下不可行时 $J_{t|c}$ 奇异，可运行时检测。
- 现代实现把"零空间严格优先"替换为 QP/HQP（含不等式），思想一致（本页上文"核心框架"）。

## 工程实践

### 动态抛投与手指短时接触：Tight Spiral

[人形机器人紧密螺旋橄榄球投掷（arXiv:2608.16642）](../entities/paper-throwing-tight-spiral-football.md) 是 WBC 与灵巧手接触控制的交叉实例：G1 腿部用 GR00T Whole-Body controller 稳定，腰臂跟踪离线优化抛投轨迹，出手时腕/指采用基于离线 MPC 的状态查表处理短暂球指接触。它说明「稳定站立、手臂加速、手指最终脱离」不能都简化为一次瞬时释放；但该方法没有公开完整可运行控制源码。

- 上层 MPC/planner 给质心与接触计划，下层 WBC 每个控制周期求解力矩；接触集合来自接触估计。
- 论文自述的实际难点同样存在：接触与近身障碍难定位，需在各层保留阻抗/柔顺（见"方法局限性"）。
- 开源落地参考：TSID、legbot-MPC-WBC、wbc_fsm（见参考来源与关联页面）。

## 方法局限性

- **强依赖模型与接触状态**：动力学模型不准、接触集合错了，整个 QP 都会偏
- **接口复杂**：上层 MPC / planner 和下层 WBC 的目标格式对齐很麻烦
- **调参成本高**：任务权重、优先级、阻抗参数经常比公式本身更难调
- **不直接提供高层策略**：WBC 擅长“怎么执行”，不天然回答“下一步想做什么”

## 关键概念

### Floating Base
人形机器人在空中时，base（躯干）的位置和朝向不在控制输入的直接控制下，需要通过接触力来驱动。

### Contact Schedule
什么时候哪只脚/手在接触地面，决定了可用力和平衡策略。

### Centroidal Dynamics
用质心动力学代替全关节动力学，更高效但精度略低。

## 经典理论线（Sentis–Khatib）

| 顺序 | 文献 | 本库节点 |
|------|------|----------|
| 1 | Khatib (1987) Operational Space Formulation | [OSF 实体](../entities/paper-operational-space-formulation.md) |
| 2 | Khatib et al. (2004) *Whole body dynamic behavior and control of human-like robots* | [IJHR 2004 实体](../entities/paper-khatib-sentis-ijhr-2004-whole-body-dynamic-behavior.md) |
| 3 | Sentis & Khatib (2006) *A Whole-Body Control Framework for Humanoids Operating in Human Environments* | [ICRA 2006 实体](../entities/paper-sentis-khatib-icra-2006-whole-body-control-framework.md) |
| 4 | Fok et al. (2015) ControlIt! WBOSC 软件 | [ControlIt!](../entities/controlit.md) |

四足 **MPC→WBC** 开源参考：[legbot-MPC-WBC](../entities/legbot-mpc-wbc.md)。总览见 [hub-wbc](../overview/hub-wbc.md)。

## 学习式动作跟踪案例：Cartwheel Control

[Cartwheel Control](../entities/cartwheel-control.md) 公开 RP1、Asimov-1、G1 三款机器人专属跟踪权重，以 50 Hz 输出 PD 位置目标，在 200 Hz MuJoCo Warp 仿真中回放。它属于**学习式参考运动跟踪**，与上文 QP/HQP WBC 是不同技术路线；目前公开推理/仿真代码及权重，训练实现与实机验证仍缺乏公开证据。

## 参考来源

- [DKWBC（arXiv:2611.09605）全文归档](../../sources/papers/dkwbc_arxiv_2611_09605.md) — 浮基逆动力学跟踪与 RL 平衡残差。

- [khatib_sentis_ijhr_2004_whole_body_dynamic_behavior.md](../../sources/papers/khatib_sentis_ijhr_2004_whole_body_dynamic_behavior.md) — WBC 系统化起点（IJHR 2004）
- [sentis_khatib_icra_2006_whole_body_control_framework.md](../../sources/papers/sentis_khatib_icra_2006_whole_body_control_framework.md) — 人形环境 WBC 框架（ICRA 2006）
- Sentis & Khatib, *Synthesis of Whole-Body Behaviors Through Hierarchical Control of Behavioral Primitives* — WBC 早期基础论文
- Del Prete et al., *Task Space Inverse Dynamics* — WBC 动力学一致控制核心工作
- [sources/repos/isaaclab_decoupled_wbc.md](../../sources/repos/isaaclab_decoupled_wbc.md) — HTD 解耦 WBC（Isaac Lab teacher/student + G1 部署）
- [零空间控制论文簇](../../sources/papers/null_space_control.md) — 任务优先级的连续时间投影；HQP 是不等式升级
- [TSID (Task Space Inverse Dynamics)](https://github.com/stack-of-tasks/tsid) — 开源 WBC 实现
- [Whole-Body Control 论文导航](../../references/papers/whole-body-control.md) — 论文集合
- [机器人论文阅读笔记：Expressive Whole-Body Control](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/03_High_Impact_Selection/Expressive_Whole-Body_Control_for_Humanoid_Robots/Expressive_Whole-Body_Control_for_Humanoid_Robots.html)
- [机器人论文阅读笔记：ExBody2](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/03_High_Impact_Selection/ExBody2_Advanced_Expressive_Whole-Body_Control/ExBody2_Advanced_Expressive_Whole-Body_Control.html)
- [sources/papers/gentlehumanoid_upper_body_compliance.md](../../sources/papers/gentlehumanoid_upper_body_compliance.md) — GentleHumanoid 原始资料摘录（上半身柔顺 / 接触丰富人机交互）
- [sources/papers/learn_weightlessness.md](../../sources/papers/learn_weightlessness.md) — Learn Weightlessness (WM) 来源摘要
- [sources/papers/bfm_survey_arxiv_2506_20487.md](../../sources/papers/bfm_survey_arxiv_2506_20487.md) — BFM 综述（arXiv:2506.20487，TPAMI 2025）
- [sources/repos/awesome_bfm_papers.md](../../sources/repos/awesome_bfm_papers.md) — awesome-bfm-papers 精选列表
- [sources/papers/g1_confined_space_wbp_arxiv_2608_10220.md](../../sources/papers/g1_confined_space_wbp_arxiv_2608_10220.md) — G1 狭窄空间全身规划（arXiv:2608.10220）
- [sources/blogs/gemini_robotics_2_whole_body.md](../../sources/blogs/gemini_robotics_2_whole_body.md) — Gemini Robotics 2 全身控制产品叙事（闭源对照）
- [sources/papers/bfm_humanoid_arxiv_2509_13780.md](../../sources/papers/bfm_humanoid_arxiv_2509_13780.md) — BFM 论文摘要（CVAE + 位级掩码 + 在线蒸馏的人形 WBC 基础模型，arXiv:2509.13780）
- [sources/papers/pilot_arxiv_2601_17440.md](../../sources/papers/pilot_arxiv_2601_17440.md) — PILOT：感知统一 loco-manipulation 低层控制器（arXiv:2601.17440）
- [机器人论文阅读笔记：GentleHumanoid](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/04_Loco-Manipulation_and_WBC/GentleHumanoid__Learning_Upper-body_Compliance_for_Contact-rich_Human_and_Object/GentleHumanoid__Learning_Upper-body_Compliance_for_Contact-rich_Human_and_Object.html)

- [刚-软混合链路人形机器人建模与控制（arXiv:2610.15073）](../entities/paper-rigid-soft-hybrid-link-humanoid.md) — PCS 柔性体建模、逆运动学与主动柔顺优化。
## 关联页面

- [Floating-Base Distillation：训练期无腿模型加速上层技能](../entities/paper-floating-base-distillation.md) — 保留冻结 WBC 的接口与负载响应，训练时以浮动基仿真替换完整本体，评测再换回原 WBC。

- [具身三层控制架构](./embodied-three-layer-control-architecture.md) — WBC 在「小脑层」与 VLA 大脑、反射安全链的分工
- [具身智能高频面试题库](../entities/embodied-interview-qa.md) — 卷六腿足 / WBC / 遥操作面试速查
- [Locomotion](../tasks/locomotion.md)
- [Imitation Learning](../methods/imitation-learning.md)
- [WBC vs RL](../comparisons/wbc-vs-rl.md)
- [Sim2Real](./sim2real.md)
- [Contact Estimation](./contact-estimation.md) — WBC 的接触集合来自接触估计，直接影响约束矩阵
- [雅可比矩阵](../formalizations/robot-jacobian.md) — 任务速度/力经 $J$ / $J^\top$ 投影到关节
- [零空间控制](./null-space-control.md) — 冗余任务的显式投影；HQP 是其不等式升级
- [SWAP：测试时可控的人形全身避障](../entities/paper-swap-humanoid-collision-avoidance.md) — 感知条件扩散动作提案 + 低层 RL 稳定控制的分层示例；代码待开放
- [李群、李代数与刚体旋转](../formalizations/lie-group-rigid-body-motions.md) — 任务空间 twist 与 se(3) 增量
- [SE(3) 位姿表示形式化](../formalizations/se3-representation.md) — WBC 任务空间目标表示的基础
- [LEGS（论文实体）](../entities/paper-legs-embodied-gaussian-splatting-vla.md) — [SONIC](../entities/nvidia-sonic.md) 作低层 WBC 合成 loco-manip VLA 数据（arXiv:2606.01458）
- [MotionWAM（论文实体）](../entities/paper-motionwam-humanoid-loco-manipulation-wam.md) — WAM 在 **SONIC 统一 motion token** 空间预测全身行为，替代上下身分层命令接口（arXiv:2606.09215）
- [G1 Confined-Space WBP](../entities/paper-g1-confined-space-wbp.md) — 狭窄空间三阶段全身规划 + 残差跟踪（arXiv:2608.10220；UT Austin）
- [Query：什么时候该用 WBC，什么时候该用 RL？](../queries/when-to-use-wbc-vs-rl.md)
- [wbc_fsm](../entities/wbc-fsm.md) — WBC+FSM 在 Unitree G1 上的 C++ 部署实现
- [HTD 解耦 WBC](../entities/paper-humanoid-touch-dream.md) — HTD 开源下肢+腰 RL 控制器（Isaac Lab，G1 零样本）
- [Behavior Foundation Model（BFM 概念）](./behavior-foundation-model.md) — 人形 WBC 行为基础模型 taxonomy
- [BFM（Behavior Foundation Model 论文实体）](../entities/paper-behavior-foundation-model-humanoid.md) — 把 WBC 多接口重表述为 CVAE 生成 + 位级掩码的人形基础模型
- [ReactiveBFM（论文实体）](../entities/paper-reactivebfm.md) — BFM 类 tracker + 闭环 AR-MDM 规划，缓解开环级联 exposure bias（arXiv:2606.30362）
- [GentleHumanoid（上半身柔顺运动跟踪）](../entities/paper-gentlehumanoid.md) — 在 motion tracking 中集成阻抗参考动力学与可调力阈值
- [PILOT（论文实体）](../entities/paper-pilot-perceptive-loco-manipulation.md) — 学习型 **单阶段 MoE 全身 LLC**：LiDAR 高程图 + 跨模态编码，作 loco-manipulation 上层 API（arXiv:2601.17440）
- [PADP（论文实体）](../entities/paper-padp-projection-legged-loco-manipulation.md) — 四足+臂：**策略动作→全身动力学投影**（RA-L 2026，Go2/LYNX M20 + Z1；DOI:10.1109/lra.2026.3734869）
- [KungfuBot 2 / VMS](../entities/paper-notebook-kungfubot-2.md) — OMoE 单策略多技能低层全身控制器，可作 text-to-motion 执行层（[PBHC](../../sources/repos/pbhc.md)）
- [KungfuBot](../entities/paper-notebook-kungfubot-physics-based-humanoid-whole-body-cont.md) — 高动态武术/舞蹈 physics-based WBT 真机案例
- [ergoCub Shared Embodied Intelligence](../entities/paper-ergocub-shared-embodied-intelligence.md) — 人因指标驱动的硬件–分层 WBC 联合优化（*Nat Mach Intell* 2026；adam + shared-controllers）
- [关节编码器选型（光电 / 磁 / 电感）](./joint-encoder-selection.md) — 电机侧 vs 输出侧反馈、双编码器与「分辨率≠精度」硬件前提
- [Gemini Robotics](../entities/gemini-robotics.md) — 学习式「全身 VLA」产业对照；**不替代** QP/分层 WBC 与接触约束栈
- [Immersive Social VR+LLM（论文实体）](../entities/paper-immersive-social-vr-llm-humanoids.md) — 语音高层 locomotion + VR 臂手分层遥操作（H1；非统一全身跟踪）
- [FWBC-VLA](../entities/paper-fwbc-vla.md) — 无 F/T 残差力同时条件化 VLA 与轮足底盘补偿（arXiv:2609.03889；未开源）
- [EAGLE-WBC](../entities/paper-notebook-embodiment-aware-generalist-specialist-distillat.md) — generalist→specialist→DAgger 迭代蒸馏 + 统一速度/高度/pitch 指令，单策略跨 H1/G1/T1/N1/Adam（ICRA 2026；未开源）
- [PredActor](../entities/paper-predactor.md) — joint state–action 扩散直接输出 G1 全身动作，CG/CFG 可 steer，Orin NX 机载 50 Hz（arXiv:2609.24840；公开 MuJoCo 评测代码与 checkpoint，训练/真机部署未开放）
- [TRACE（人形跨形态迁移）](../entities/paper-trace-humanoid-transfer.md) — 预训练全身控制器（SONIC）跨本体迁移的低成本路线：G1→H2，PHUMA 运动成功率 96.08%（作者报告）
- [COWBOY](../entities/paper-cowboy-contextual-whole-body-manipulation.md) — 环境感知 WBC 负责无碰接近、局部 RL 专家负责接触抓取，再蒸馏为协调底座/手臂/灵巧手/主动视觉的单一移动操作策略
- [OpenHLM](../entities/paper-loco-manip-161-154-openhlm.md) — 全身原生人形 VLA 配方：高层 ~10 Hz 输出 32-D 身体参考（根姿态 3 + G1 29 关节）+ 2 夹爪，SONIC 类跟踪器 ~50 Hz 出关节目标；关节空间优于 81-D SMPL（四任务进度 88% vs 75%；arXiv:2606.22174）

## 继续深挖入口

如果你想沿着 WBC 继续往下挖，建议从这里进入：

### 论文入口
- [Whole-Body Control 论文导航](../../references/papers/whole-body-control.md)

### 工具 / Repo 入口
- [Utilities / Tooling](../../references/repos/utilities.md)

## 推荐继续阅读

- [机器人论文阅读笔记：Scalable and General Whole-Body Control for Cross-Humanoid Locomotion](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/05_Locomotion/XHugWBC__Scalable_and_General_Whole-Body_Control_for_Cross-Humanoid_Locomotion/XHugWBC__Scalable_and_General_Whole-Body_Control_for_Cross-Humanoid_Locomotion.html)
- [机器人论文阅读笔记：HugWBC A Unified and General Humanoid Whole-Body Controller](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/03_High_Impact_Selection/HugWBC_A_Unified_and_General_Humanoid_Whole-Body_Controller/HugWBC_A_Unified_and_General_Humanoid_Whole-Body_Controller.html)
- [ATOM01-Train](https://github.com/Roboparty/atom01_train)
- [TSID (Task Space Inverse Dynamics)](https://github.com/stack-of-tasks/tsid)

## 处理非自稳定运动与失重

传统的 WBC 通常强加严格的轨迹跟踪和自稳定约束，这在处理如坐下、躺下或靠墙等非自稳定（non-self-stabilizing, NSS）运动时显得局限。在这些任务中，机器人需要与环境建立安全的接触以完成动作。**Learn Weightlessness** (Xin et al., 2026) 提出通过学习人类的“失重”机制（即选择性地放松特定关节），允许身体与环境产生被动接触并稳定。这种思路通过引入动态放松增益调节网络，提供了一种从严格 WBC 轨迹跟踪向生物启发的环境适应性过渡的有效方案。
