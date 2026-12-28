# 扩散与流匹配策略（Diffusion & Flow Matching）

**首屏导读**：

- **为谁**：已会 BC / ACT，想读透扩散与流匹配策略八篇代表作的人。
- **路径**：Stage 1–8 · Diffusion Policy → DiT 配方 → RDT-1B → π₀ → GR00T N1 / N1.5 → Dita → PredActor。
- **纵深路线**：专题路线：与 [VLA 纵深](depth-vla.md) Stage 1–2 重叠，但按动作生成机制的演进排序。

## 按目标选读

<a id="study-guide"></a>

- **起步**　准备带时间戳的取放示范，先读[滚动执行](../wiki/concepts/receding-horizon-policy-execution.md)。标出预测的动作块中真正送给控制器的前几步。
- **任务选读**　先读 Stage 1、4，通过动作编解码往返测试，再做[采样器对照](#lab-d31)。T2 核对实际网络求值次数和耗时，T3 在同一批仿真布局上计入超时与抓空。研究骨干再回 Stage 2。
- **研究复现**　从 [Diffusion Policy](../wiki/entities/paper-diffusion-policy.md) 的去噪读到 [π₀](../wiki/entities/paper-pi0.md) 的速度场。固定编码器、动作跨度和训练预算，按相同求值次数与相同截止时间选优，结论会逆转吗？
- **带回主线**　交给 [M10](motion-control.md#module-m10) 两种预算下的成功率、端到端延迟和首个超期动作块。

## 路线一览

```mermaid
flowchart TB
  DP["① Diffusion Policy<br/><em>noise → denoise → chunk</em>"]
  RDiT["② Ingredients / DiT-Block<br/><em>U-Net → Transformer + AdaLN</em>"]
  RDT["③ RDT-1B<br/><em>1B 扩散基础模型 · 64 步 chunk</em>"]
  PI["④ π₀<br/><em>VLM + Action Expert + Flow Matching</em>"]
  G1["⑤ GR00T N1<br/><em>VLM + FM DiT · 人形</em>"]
  G15["⑥ GR00T N1.5<br/><em>Eagle + cross-attn DiT + FLARE</em>"]
  DITA["⑦ Dita VLA<br/><em>大型 multimodal DiT denoise chunk</em>"]
  PA["⑧ PredActor<br/><em>人形 joint state–action diffusion · 机载 50 Hz</em>"]

  DP --> RDiT --> RDT --> PI --> G1 --> G15 --> DITA
  DITA -. "人形控制 / onboard 专题" .-> PA

  classDef paper fill:#142a3a,stroke:#e74c3c,stroke-width:2px,color:#fff
  class DP,RDiT,RDT,PI,G1,G15,DITA,PA paper
```

## 这条路径怎么用

- **推荐度（用户策展）**：①②④⑤⑥⑧为 ★★★★★；③⑦为 ★★★★☆；③适合理解 **十亿级 Robotics Diffusion Transformer**，⑦与②的 IL 配方互补、偏 **OXE 通才 VLA**。
- 每篇先抓 **action chunk** 与 **推理时 horizon**（receding horizon / 异步执行），再抓 **条件注入**（CNN/U-Net、adaLN、cross-attn VLM、flow 速度场）。
- [模仿学习纵深](depth-imitation-learning.md) Stage 3 已覆盖 DP 概念时可 **跳过重复**，从 Stage ② 进入。
- **机器人实战预习（可选）：** [Xbotics Handbook 第10讲](../wiki/entities/xbotics-handbook-lecture-10.md) — 从 ACT 到条件去噪与速度场回归，明确 NFE、动作分块、滚动重规划；课程可运行实验以 ACT 为主，不是三者性能对照实验。
- **课前补基础（可选，不占 8 篇代表作名额）：** [MIT 6.S184：Flow Matching & Diffusion Models（2026）](../wiki/overview/mit-flow-matching-diffusion-2026.md) 配官方 Lab 1–3，从 ODE/SDE、条件概率路径、CFG 到 DiT/VAE。先完成 Lab 1–2 再读 ① Diffusion Policy / ④ π₀，可用源码区分速度场积分与去噪采样；该课本身不研究机器人动作控制。
- 图中箭头表示建议对比顺序，不表示后作直接继承前作；**扩散/流匹配是训练与采样机制，DiT 是骨干结构**，两条轴可组合。FM 仍需积分，少步/单步效果须由具体模型与实验确认。

<a id="lab-d31"></a>

### 用相同的动作预算比较两种采样器

做实验先读 ① 的滚动执行和 ④ 的速度场，再回 ② 看骨干。用 [M10 取放](motion-control.md#module-m10)的同一组示范，先通过[动作往返检查](depth-vla.md#lab-d32)。以下数字是练习配置，八篇论文的原始成绩各按原协议解读。

1. **固定任务。** 冻结视觉编码器，给同规模的[动作头](depth-model-architecture.md#d12-head)相同训练集、归一化、训练步数、批大小及调参次数。一个学预测噪声，用 DDIM 采样，另一个学条件直线路径的速度场，用欧拉法积分。两者预测的动作序列都按 20 Hz 采样，每块 16 步，执行前 4 步后重规划。记录各自训练耗时。
2. **固定求值次数。** 两边都关闭额外引导，每次只采一个动作块。用相同的初始噪声和观测，分别做 4、8、16 次网络求值（NFE）。按实际前向次数计费，换成每步求值两次的积分器时，4 步就要记 8 次。
3. **固定时间上限。** 在同一设备上预热，批大小为 1，同步计时。举例要求从采样观测到首个动作送达不超过 50 ms。各自在验证集选出无超期且取放成功率最高的配置，平分时取 NFE 较少者，冻结后再测留出集。若全部超期，注明无可用配置。每次超期都丢弃迟到动作并按相同规则终止该回合，计作失败。

**T2**　交采样代码、配置和前向计数测试，记录解码耗时与[端到端 P99](depth-model-architecture.md#d12-budget)。**T3**　在相同布局、目标扰动和种子下闭环复跑，分别交同 NFE 与同时限两张表。列成功数与总数、超期比例、执行前缀交界处的末端速度跳变量和失败片段。若少步提速却常抓空，先回放接近目标的动作块。做研究时按[配对报告](depth-embodied-eval.md#lab-d27)补充独立布局上的差值区间。

**命名消歧**

| 简称 | 指什么 | 实体页 |
|------|--------|--------|
| 图像 DiT | ImageNet 类条件生成（Peebles & Xie） | [paper-dit-scalable-diffusion-transformers](../wiki/entities/paper-dit-scalable-diffusion-transformers.md) |
| DiT-Block Policy | 2410.10088 机器人 IL 配方 | [paper-robotic-dit-ingredients-dit-block-policy](../wiki/entities/paper-robotic-dit-ingredients-dit-block-policy.md) |
| ScaleDP | 2409.14411 DP-T 缩放（可选插读） | [paper-scaledp-scaling-diffusion-transformer-policy](../wiki/entities/paper-scaledp-scaling-diffusion-transformer-policy.md) |
| Dita | 2503.19757 通才 VLA（前序 2410.15959） | [paper-dita-scaling-diffusion-transformer-vla](../wiki/entities/paper-dita-scaling-diffusion-transformer-vla.md) |

**代码演进提示：** ⑦ 早期仓库 [zhihou7/dit_policy_vla](https://github.com/zhihou7/dit_policy_vla) 与项目页 [dit_policy_vla](https://zhihou7.github.io/dit_policy_vla/) 已演进为 canonical **[RoboDita/Dita](https://github.com/RoboDita/Dita)** + [robodita.github.io](https://robodita.github.io/)。

---

## Stage 1 · Diffusion Policy（① ★★★★★ · 先看）

### 核心问题

- **noise action → denoise → action chunk** 如何闭环？
- **Receding horizon** 与 **action horizon / execution horizon** 各指什么？

### 推荐读什么

- [Score Smoothing](../wiki/entities/paper-score-smoothing-diffusion-generalization.md) — 读懂低噪声 score、记忆与局部泛化的权衡，论文为图像扩散实验，迁移到动作策略需另做闭环验证。

- [Diffusion Policy 实体](../wiki/entities/paper-diffusion-policy.md) · [方法页](../wiki/methods/diffusion-policy.md) · [receding horizon](../wiki/concepts/receding-horizon-policy-execution.md)
- 项目：<https://diffusion-policy.cs.columbia.edu/> · 代码：<https://github.com/real-stanford/diffusion_policy> · arXiv：<https://arxiv.org/abs/2303.04137>

### 学完输出什么

- 能画一张 DDPM 训练/推理环，并说明为何 U-Net 成为默认去噪骨干。

---

## Stage 2 · The Ingredients for Robotic Diffusion Transformers（② ★★★★★）

### 核心问题

- DP 的 **U-Net 为什么可以换成 Transformer**？
- **DiT Block、Attention、AdaLN、action chunk、Transformer depth** 如何一起 stabilise 训练？

### 推荐读什么

- [DiT-Block Policy 实体](../wiki/entities/paper-robotic-dit-ingredients-dit-block-policy.md)
- **跨领域选读（不占本路线 8 篇主线）**：[Diffusion Planner（ICLR 2025）](../wiki/entities/paper-diffusion-planner-autonomous-driving.md) — DiT 联合生成自动驾驶自车/邻车未来轨迹并可微引导，适合对比车辆轨迹规划与机器人动作块扩散的输入、输出和闭环协议。
- 项目：<https://dit-policy.github.io/> · 代码：<https://github.com/SudeepDasari/dit-policy> · arXiv：<https://arxiv.org/abs/2410.10088>

### 学完输出什么

- 能解释 **adaLN-Zero** 与 DP 论文里 **cross-attn Transformer 难训** 的关系。

---

## Stage 3 · RDT-1B（③ ★★★★☆）

### 核心问题

- **Language + 多相机 RGB + robot state** 如何进 **1B 扩散 Transformer**？
- 为何输出 **未来 64 个 actions** 的 chunk？

### 推荐读什么

- [RDT-1B 实体](../wiki/entities/paper-rdt-1b.md)
- 项目：<https://rdt-robotics.github.io/rdt-robotics/> · 代码：<https://github.com/thu-ml/RoboticsDiffusionTransformer> · HF：<https://huggingface.co/robotics-diffusion-transformer/rdt-1b> · arXiv：<https://arxiv.org/abs/2410.07864>

### 学完输出什么

- 能区分 **IL 配方论文（②）** 与 **foundation-scale 预训练（③）** 的数据与算力假设。

---

## Stage 4 · π₀（④ ★★★★★ · Flow Matching 机器人入门）

### 核心问题

- **VLM + Action Expert + Flow Matching + action chunk** 如何改变训练目标与采样器？为什么 FM 本身不保证一步生成或低延迟？
- 与 Octo / OpenVLA 动作头的差异？

### 推荐读什么

- [Flow Matching 原论文导读](../wiki/entities/paper-flow-matching-generative-modeling.md) — 先理解怎样从条件概率路径构造速度监督，以及为何训练损失无需积分常微分方程。采样时仍要按速度场积分。
- [最优控制视角下的流策略优化全景](../wiki/queries/flow-policy-optimal-control-map.md) — 进阶衔接 RL/偏好后训练：横向对比 [VGG-Flow](../wiki/entities/paper-vgg-flow.md)（确定性 HJB）、[Adjoint Matching](../wiki/entities/paper-adjoint-matching.md)（memoryless SDE + 精简伴随）与 [QAM](../wiki/entities/paper-qam.md)（连续控制 TD 学习与动作块抽取）。
- [π₀ 实体](../wiki/entities/paper-pi0.md)
- [iMFPO](../wiki/entities/paper-imfpo.md) — 以漂移感知的速度对齐优化一步 Mean Flow 策略；区分动作生成时延与整机控制频率。
- 博客：<https://www.physicalintelligence.company/blog/pi0> · 代码：<https://github.com/Physical-Intelligence/openpi> · arXiv：<https://arxiv.org/abs/2410.24164>

### 学完输出什么

- 能说明 **flow matching 速度场** 与 **扩散噪声预测** 在训练目标上的对应直觉。

---

## Stage 5 · GR00T N1（⑤ ★★★★★ · 人形 / NVIDIA）

### 核心问题

- **Vision + Language → VLM → DiT Action Head → Flow Matching → action chunk** 双系统如何分工？

### 推荐读什么

- [GR00T N1 实体](../wiki/entities/paper-hrl-stack-34-gr00t-n1.md) · [Isaac GR00T 平台](../wiki/entities/isaac-gr00t.md)
- GEAR · 代码：<https://github.com/NVIDIA/Isaac-GR00T> · arXiv：<https://arxiv.org/abs/2503.14734>

### 学完输出什么

- 能对照 π₀ 与 GR00T 的 **embodiment 接口** 与 **数据金字塔** 差异。

---

## Stage 6 · GR00T N1.5（⑥ ★★★★★ · 紧接 N1）

### 核心问题

- **Eagle VLM → cross-attention → DiT → state + noisy actions → FM velocity → chunk** 相对 N1 改了什么？
- **FLARE** 为何让人类视频进入 post-train？

### 推荐读什么

- [GR00T N1.5 实体](../wiki/entities/paper-gr00t-n1-5.md)
- 项目：<https://research.nvidia.com/labs/gear/gr00t-n1_5/> · HF：<https://huggingface.co/nvidia/GR00T-N1.5-3B>

### 学完输出什么

- 能引用 GEAR 页上的 **语言跟随率 / 少样本 RoboCasa** 数字说明 N1→N1.5 增益。

---

## Stage 7 · Diffusion Transformer Policy / Dita（⑦ ★★★★☆）

### 核心问题

- 为何不再用 **小 diffusion action head**，而用 **大型 multimodal DiT** 对整个 **action chunk** denoise？
- 与 Octo 的小 MLP **扩散去噪头**、OpenVLA 的离散动作 token 对比，条件注入和输出分布各有什么差异？

### 推荐读什么

- [Dita 实体](../wiki/entities/paper-dita-scaling-diffusion-transformer-vla.md)
- 项目：<https://robodita.github.io/> · 代码：<https://github.com/RoboDita/Dita> · arXiv：<https://arxiv.org/abs/2503.19757>（前序 <https://arxiv.org/abs/2410.15959>）

### 学完输出什么

- 能说明 **in-context 扩散 Transformer VLA** 与 ② 单任务 IL 配方的边界。

---

## Stage 8 · PredActor（⑧ ★★★★★ · 人形扩散策略机载控制专题）

### 核心问题

- 联合预测未来状态与动作，如何让未来状态只作为**内部 steering surface**，同时把动作直接交给机器人？
- **Classifier guidance（CG）+ classifier-free guidance（CFG）** 如何在同一策略中支持目标引导与文本行为条件？
- rolling denoising 与运行时优化怎样满足 **Jetson Orin NX 上 50 Hz** 控制周期？

### 推荐读什么

- [PredActor 实体](../wiki/entities/paper-predactor.md)
- 项目页：<https://masteryip.github.io/predactor.github.io/> · 官方发布仓：<https://github.com/MasterYip/PredActor> · arXiv：<https://arxiv.org/abs/2609.24840>
- **复现边界（2026-11-19）：** 公开仓（MIT）已开放 MuJoCo Web UI 评测、数据采集染色、离线 BC 训练（`train.py`）与 Unitree G1 LibTorch C++ 部署代码，HF 发布对应 checkpoint；目前仅 DAgger 模块尚未开放。详见 PredActor 实体页及[评测代码](https://github.com/MasterYip/PredActor)。

### 学完输出什么

- 能解释 joint state–action diffusion 与 action-only diffusion 的差别，并判断完整 callback 的 p95 是否满足 20 ms 预算。

---

## 机制演进（一图串记）

```mermaid
flowchart LR
  A["Diffusion Policy<br/>动作 = 去噪"] --> B["Robotic DiT<br/>U-Net → Transformer"]
  B --> C["π₀ / GR00T<br/>Diffusion → Flow Matching"]
  C --> D["Dita<br/>大 DiT = 动作生成器"]
  D -. "人形机载控制专题" .-> E["PredActor<br/>joint state + action diffusion<br/>CFG + CG · Orin NX 50 Hz"]
```

## 快速入口汇总

| 序号 | 论文 | /wiki 实体 |
|------|------|-----------|
| ① | Diffusion Policy | [paper-diffusion-policy](../wiki/entities/paper-diffusion-policy.md) |
| ② | Ingredients / DiT-Block | [paper-robotic-dit-ingredients-dit-block-policy](../wiki/entities/paper-robotic-dit-ingredients-dit-block-policy.md) |
| ③ | RDT-1B | [paper-rdt-1b](../wiki/entities/paper-rdt-1b.md) |
| ④ | π₀ | [paper-pi0](../wiki/entities/paper-pi0.md) |
| ⑤ | GR00T N1 | [paper-hrl-stack-34-gr00t-n1](../wiki/entities/paper-hrl-stack-34-gr00t-n1.md) |
| ⑥ | GR00T N1.5 | [paper-gr00t-n1-5](../wiki/entities/paper-gr00t-n1-5.md) |
| ⑦ | Dita | [paper-dita-scaling-diffusion-transformer-vla](../wiki/entities/paper-dita-scaling-diffusion-transformer-vla.md) |
| ⑧ | PredActor（人形机载控制专题） | [paper-predactor](../wiki/entities/paper-predactor.md) |

## 和其他页面的关系

- 完整成长路线参考：[主路线：运动控制 → 物理智能全栈成长路线](motion-control.md)
- 相关纵深路线（按主题邻近，完整目录见 [路线总览](motion-control.md#depth-optional-index)）：
  - 广义 VLA 部署与数据：[VLA 纵深](depth-vla.md)
  - DP 在 IL 路线中的位置：[模仿学习纵深](depth-imitation-learning.md) Stage 3
  - 人形整机栈：[BFM 纵深](depth-bfm.md) Stage 4（高层 VLA + 低层 WBC）
  - 骨干族谱：[模型架构纵深](depth-model-architecture.md)

## 参考来源

- 各 Stage 的原始论文与官方项目入口；[Octo 官方说明](https://github.com/octo-models/octo)明确其为 Transformer-based diffusion policy，不能将小 MLP 去噪头误读成普通单次回归头。
- [Flow Matching 原文 §4](https://arxiv.org/html/2210.02747v2) — 扩散路径与条件 OT 路径均可用于 FM，条件直线路径不保证边缘场为最优传输解。
