---
type: method
tags: [imitation-learning, vla, action-chunking, latency, transformers, deployment]
status: complete
updated: 2027-01-01
summary: "Action Chunking 让策略一次输出未来多步动作序列，以降低长时序误差并缓解高延迟模型与高频控制器之间的时域错配；机制上可拆为延迟观测条件化与隐式集成，部署不必等于播放整段 chunk；长 open-loop 执行多因短上下文模仿非马尔可夫专家。"
sources:
  - ../../sources/papers/discrete_forcing_arxiv_2609_39526.md
  - ../../sources/repos/act-aloha.md
  - ../../sources/papers/imitation_learning.md
  - ../../sources/papers/diffusion_and_gen.md
  - ../../sources/papers/humanoid_touch_dream.md
  - ../../sources/repos/xiaomi-robotics-0.md
  - ../../sources/papers/taco_tactile_sensor_benchmark_arxiv_2605_21976.md
  - ../../sources/papers/why_action_chunking_improves_bc_corl2026.md
  - ../../sources/papers/spd_corl_2026.md
  - ../../sources/papers/wam_realtime_async_arxiv_2608_01880.md
  - ../../sources/courses/sergey_levine_diffusion_rl_robotics_simons_youtube.md
  - ../../sources/papers/nestdex_arxiv_2608_13362.md
  - ../../sources/papers/revisiting_open_loop_action_chunking_arxiv_2608_15938.md
  - ../../sources/papers/autohorizon_arxiv_2602_21445.md
  - ../../sources/papers/chunktrust_arxiv_2609_39754.md
  - ../../sources/papers/arli_arxiv_2608_23831.md
  - ../../sources/papers/video2door_traversal_arxiv_2608_20251.md
  - ../../sources/papers/receding_horizon_il_primary_refs.md
  - ../../sources/blogs/seohong_behavioral_cloning_mystery.md
related:
  - ../entities/paper-anthrovla.md
  - ../entities/paper-contrastflow.md
  - ../entities/paper-s2ctrl.md
  - ../entities/paper-swiftrtc.md
  - ../entities/paper-oneflow-action-generation.md
  - ../entities/blog-srinivasan-from-vlms-to-vlas.md
  - ../entities/paper-a-simple-world-action-model.md
  - ../entities/paper-discrete-forcing.md
  - ../concepts/receding-horizon-policy-execution.md
  - ../entities/paper-act.md
  - ./behavior-cloning.md
  - ./humanoid-transformer-touch-dreaming.md
  - ./vla.md
  - ../entities/paper-flashvla.md
  - ../entities/paper-action-upcycling.md
  - ../entities/xiaomi-robotics-0.md
  - ../queries/vla-deployment-guide.md
  - ../queries/vla-with-low-level-controller.md
  - ../tasks/bimanual-manipulation.md
  - ../entities/paper-taco-tactile-sensor-benchmark.md
  - ../entities/paper-chronos.md
  - ../entities/paper-pi-r2.md
  - ../entities/paper-why-action-chunking-improves-bc.md
  - ../entities/paper-spd.md
  - ../entities/paper-autointervene.md
  - ../entities/paper-nestdex.md
  - ../entities/paper-wam-realtime-async.md
  - ../entities/paper-roboprompt.md
  - ../entities/paper-glancewam.md
  - ../entities/paper-tonav.md
  - ../entities/paper-arli.md
  - ../entities/paper-smoothrl.md
  - ../entities/paper-video2door-traversal.md
  - ../entities/paper-revisiting-open-loop-action-chunking.md
  - ../entities/paper-autohorizon.md
  - ../entities/paper-chunktrust.md
  - ../concepts/behavioral-cloning-mysteries.md
  - ../overview/sergey-levine-diffusion-expressive-policies.md
  - ../entities/fluxvla-engine.md
original:
  - ../../sources/papers/aloha_act_reading_arxiv_2304_13705_reading_teleop.md
---

# Action Chunking（动作块输出）

**Action Chunking**：让策略一次预测未来连续若干步动作，而不是每个控制周期只吐一帧动作。它最早在模仿学习和双臂操作场景里被广泛采用，现在也成为 VLA 与低层控制器结合时处理推理延迟的常见手段。

## 一句话定义

把“每一步都重新想”改成“先给一小段动作计划，再由执行层平滑落地”。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLA | Vision-Language-Action | 视觉-语言-动作多模态基础策略方向 |
| ACT | Action Chunking Transformer | 预测动作块的序列模型架构，常与 ALOHA 配套 |
| AI | Artificial Intelligence | 人工智能 |
| Manipulation | Robot Manipulation | 抓取、移动、操作物体的任务总称 |
| BC | Behavior Cloning | 将状态映射到动作的监督式模仿，易受分布偏移影响 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制基础设施 |

## 为什么重要

动作块的价值主要有两类：

1. **缓解长时序误差**：单步预测容易在时间上抖动，前一帧偏一点，后一帧继续偏，误差会累积。动作块把局部时域一起建模，更容易学到平滑一致的行为。
2. **缓解推理延迟**：当策略推理速度只有 5~20 Hz，而控制器需要 100~1000 Hz 时，动作块可以让低层在等待下一次推理结果时继续执行已有参考。

这也是 ACT、部分 diffusion policy，以及 VLA 真机部署里经常出现 chunk / horizon / buffer 设计的原因。

从动作分布一侧看，[Levine @ Simons 2026](../overview/sergey-levine-diffusion-expressive-policies.md) 把「敢输出很长的 action chunk」归因于 **扩散 / flow 等高表达力动作头**——没有足以覆盖高维多模态序列的分布族，长 chunk 在实践上难以学稳；这与下方「部署协议」讨论互补：表达力解释**为何能训长序列**，Delay / RDE 解释**部署时是否必须整段播放**。

机制上要分开三件事：**训练时拟合动作块**、**部署时是否连续播放该块**、以及 **开环执行前缀有多长（execution horizon）**。CoRL 2026 的 [Why Action Chunking Improves BC](../entities/paper-why-action-chunking-improves-bc.md) 表明：相对单步 BC 的成功率跃迁，主因更接近 **用过去观测预测动作（delayed policy）** 与 **同时学多种时延关系带来的隐式集成**；「时序一致性 / 有效地平线缩短 / 训长 chunk 的表征红利」不足以单独解释。同一 \(\hat\pi_k\) 可用 **Randomized Delay Ensemble（RDE）** 在多数设定匹配标准 chunk 执行——训练目标与执行协议可以解耦。

[Revisiting Open-Loop Execution](../entities/paper-revisiting-open-loop-action-chunking.md)（MIT / Berkeley，arXiv:2608.15938）进一步把 **长 open-loop execution horizon** 归因于 **短上下文（常见 \(T_o=1\)–\(2\)）策略模仿非马尔可夫专家**：复合误差有影响，但通常弱于专家隐状态不可观；**加长观测上下文**（如 8–20 帧）+ **double encoder** 可让 \(T_{\mathrm{exec}}^*\rightarrow 1\) 的 **完全 reactive** 策略在数据充足时优于短上下文长开环执行——与 Why AC 的「不必播完整 chunk」形成 **execution horizon ↔ context length** 互补轴。

[BC Mysteries](../concepts/behavioral-cloning-mysteries.md) 给出第三条证据：在人类风格（窄、时间相关）数据上，**无限数据** 的纯闭环 \(\pi(a_t\mid s_t)\) 可以完全失败，而 length-25 开环能做；把过去 24 帧状态拼进闭环 **并不** 自动追上开环（因果混淆 / 输入空间更大）。与 Revisiting 合并读：开环是短记忆补丁；要让闭环赢，上下文必须编码 **专家隐状态**（接触意图、分段决策），而不是更长的关节角窗口。

[AutoHorizon](../entities/paper-autohorizon.md)（ECCV 2026，flow VLA / π0.5）在 **不改权重** 的 test-time 用 **action self-attention** 为每个 chunk **动态估计 execution horizon**：稳定段拉长前缀、接触段缩短以提高 replan 频率；LIBERO 上接近 per-task static oracle。与上文「加长 \(T_o\)」正交——AutoHorizon 调 **执行协议**，Revisiting 调 **条件输入**。

[ChunkTrust](../entities/paper-chunktrust.md)（arXiv:2609.39754，清华等）同样 **冻结 base policy**，但从 **去噪 velocity 谱稳定性** 与 **executed history 边界连续性** 双证据在线选前缀；episode-local Beta 记忆跟踪阶段偏好，可选 **QHA** 学习 horizon 先验（[MIT 已开源](https://github.com/hf618/ChunkTrust)，QHA 权重 [Niugan/ChunkTrust](https://huggingface.co/Niugan/ChunkTrust)）；RoboTwin 2.0 / RoboCasa / 真机 π0.5 任务平均指标一致提升——与 AutoHorizon **信号源不同**，可作 flow chunk replan 层并列 baseline。

[Action Upcycling](../entities/paper-action-upcycling.md)（arXiv:2609.34911，SKKU/KAIST）走另一条 **训练-free** 自适应轴：不读模型内部、不额外采样，只用 **已预测 chunk 的动作速度波动** 决定 tail 复用长度；π0.5 / SmolVLA / GR00T / FastWAM 上 **policy call 减 1.2–1.7×** 且成功率不低于 baseline，与 [FlashVLA](../entities/paper-flashvla.md) 等「减单次 forward 成本」正交；[GitHub 已开源](https://github.com/star-kwon/action-upcycling)。

**Real-Time Chunking（RTC）谱系**（flow / diffusion VLA + 异步推理）：[Real-Time Chunking](../entities/paper-real-time-chunking.md)（arXiv:2506.07339，推理期 inpainting）→ [Training-Time RTC](../entities/paper-training-time-real-time-chunking.md)（arXiv:2512.05964，前缀条件化、零推理税）→ [Legato](../entities/paper-legato.md)（arXiv:2602.12978，RSS 2026，训练期重塑流动力学与三段随机调度延续，免推理期 VJP 税且压低跨块伪多模态切换）→ 训练适配对照 [REMAC](../entities/paper-remac.md)（intra-chunk mask）、[FutureRTC](../entities/paper-futurertc.md)（冻结 VLA + 执行时刻上下文预测）。工程入口：[LeRobot RTC 文档](https://huggingface.co/docs/lerobot/rtc)、社区 [openpi-rtc](../../sources/repos/openpi-rtc.md)；实证对照 [WAM 异步部署](../entities/paper-wam-realtime-async.md)。

## 主要技术路线

```mermaid
flowchart LR
  O["多视角观测 + 本体历史"] --> P["策略头<br/>(ACT / Diffusion / Flow VLA)"]
  P -->|"预测未来 K 步 chunk"| B["执行调度与前缀选择<br/>(Receding Horizon / Temporal Ensemble / RTC)"]
  B -->|"执行前 T_e 步或异步拼接"| L["底层高频控制器<br/>(100-1000 Hz)"]
  L -->|"执行状态反馈"| O
```

与标准行为克隆只预测当前动作 $a_t$ 不同，动作块方法预测：

$$
\left[a_t, a_{t+1}, \dots, a_{t+K-1}\right]
$$

其中 $K$ 是 chunk 长度。部署时通常只执行其中前若干步，然后在下一个时刻用新 chunk 覆盖或拼接旧 chunk。

常见实现：

- **固定长度 chunk**：每次输出未来 4~32 步动作
- **重叠滚动执行（经典 receding horizon）**：每次只执行前缀 \(T_e\)，未执行后缀被下一次预测 **丢弃**——[Diffusion Policy](../entities/paper-diffusion-policy.md) 原论文写法；详见 [滚动预测执行](../concepts/receding-horizon-policy-execution.md)
- **Temporal Ensembling（ACT 默认）**：**每步** 都预测重叠 chunk，对同一时刻的多条预测 **加权融合**——**不等价** 于上一种 RH
- **带 buffer 的异步执行**：策略线程低频更新 chunk，控制线程高频消费 chunk

## 和单步预测的区别

| 维度 | 单步动作预测 | Action Chunking |
|------|-------------|----------------|
| 输出形式 | 当前一步动作 | 未来多步动作序列 |
| 平滑性 | 容易抖动 | 更容易保持时序连续 |
| 长时序误差 | 容易 compounding error | 更稳，但不是彻底消除 |
| 延迟容忍 | 低 | 高 |
| 部署复杂度 | 低 | 需要 buffer / 覆盖策略 |

## 在机器人里的典型用途

### 1. 双臂模仿学习

双臂操作往往需要跨几百毫秒的协调，单步预测容易出现两臂不同步。动作块可以在一个时间窗里同时预测两臂未来动作，减少“左手已经到位，右手还没跟上”的时序问题。

### 2. VLA 真机部署

VLA 推理常有 50ms 以上延迟，因此不适合直接做高频闭环。更现实的做法是：

- VLA 输出 action chunk 或末端位姿 chunk
- 中间层做插值、限幅和安全过滤
- 低层控制器按高频消耗 chunk

[RoboPrompt](../entities/paper-roboprompt.md) 把动作块用作人机协同接口：用户在图像上给出点、轨迹或粗略方向，Evo-1 生成动作草案，再由 diffusion / flow-matching 策略细化。
[Xiaomi-Robotics-0](../entities/xiaomi-robotics-0.md) 把 **异步 chunk** 推进一步：在 **推理耗时 Δtinf** 内仍执行当前 chunk 的未消费步，并对下一 chunk 用 **已提交动作前缀** 条件化；训练侧用 **Λ 形注意力、前缀随机遮蔽与损失重加权** 减轻「模型抄前缀、弱化视觉反馈」的捷径行为（细节以论文为准）。

### 3. 接触丰富任务

在插拔、擦拭、拧紧这类任务里，动作块有助于保持短时间内的动作一致性，避免策略因为每一帧独立采样而频繁切换接触意图。

[HTD](./humanoid-transformer-touch-dreaming.md) 把 action chunking 用在人形接触丰富型任务上：动作输出仍是短 horizon chunk，但训练时额外预测未来手部力和触觉 latent，减少 chunk 内“动作看似平滑但接触状态没学到”的问题。

[SPD](../entities/paper-spd.md) 在 56-DoF 双臂灵巧手上给出互补证据：单帧条件时 8 步 chunk 会抖崩，π0 风格的单帧 + 32 步也明显弱；加上 **32 步 visuomotor 历史** 后，短 8 步 chunk 反而最强——时序一致性来自上下文，反应来自短计划。该配置也是仿真预训练收益最大的一档（平均进度 +18 点）。

## 设计时要注意什么

### Chunk 长度不能盲目变大

块越长，延迟容忍越高，但也越容易：

- 对环境变化反应慢
- 在 chunk 边界发生跳变
- 把错误动作持续执行更久

通常要根据任务频率和模型延迟选取：桌面操作常见 4~16 步，人形或高延迟 VLA 会配合更长 chunk 和更强的 fallback。

### 需要边界处理

最常见的问题不是 chunk 本身，而是两个 chunk 之间怎么切：

- 是否对首尾做插值
- 是否保留旧 chunk 后半段
- 是否允许新 chunk 立即覆盖旧计划

如果边界处理差，动作块会在切换瞬间产生明显抖动。

### 必须有 fallback

如果下一次推理结果迟到，系统不能直接空转。通常要有：

- 保持当前姿态
- 低速回零
- 打开夹爪 / 撤退
- 用上一段 chunk 的最后安全姿态继续执行

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant E as 环境
  participant R as eval_bc
  participant P as ACTPolicy
  participant B as all_time_actions
  loop 每个控制步
    E->>R: 返回当前关节状态和相机帧
    R->>P: 推理当前时刻起的动作块
    P->>R: 返回 all_actions
    R->>B: 把本次预测写到对应的未来时间列
    R->>B: 取所有覆盖当前时刻的预测
    B->>R: 返回重叠动作候选
    R->>R: 指数加权聚合并反归一化
    R->>E: step 执行当前单步目标
  end
```

ACT 评测中开启 temporal_agg 时每步查询策略并重叠融合。同时支持按 query_frequency 查询的非聚合路径，图只画前者。

> 核对依据（2026-12-07，静态阅读）：[`tonyzhaozh/act@742c753c`](https://github.com/tonyzhaozh/act/tree/742c753c0d4a5d87076c8f69e5628c79a8cc5488) 的 [`imitate_episodes.py`](https://github.com/tonyzhaozh/act/blob/742c753c0d4a5d87076c8f69e5628c79a8cc5488/imitate_episodes.py)、[`policy.py`](https://github.com/tonyzhaozh/act/blob/742c753c0d4a5d87076c8f69e5628c79a8cc5488/policy.py)。

## 常见误区

- **误区 1：动作块等于规划。**  
  不完全是。它更像短时动作预测或执行缓冲，不等于全局任务规划。
- **误区 2：用了 chunk 就不会有 compounding error。**  
  只是在局部时域里更稳，长时间滚动执行仍会积累误差；理论尺度上 AC 与 delayed policy 同为 \(\mathcal{O}((k+1)^{H/k}\epsilon)\)，并不能神奇消除指数复合（见 [Why AC Improves BC](../entities/paper-why-action-chunking-improves-bc.md)）。
- **误区 3：chunk 越长越好。**  
  过长会削弱反馈，环境一变化就可能整段动作都过期。
- **误区 4：成功了就一定是「时序一致性」或「有效地平线变短」。**  
  对照实验里，只条件于过去观测的 Delay / 随机时延 RDE 常能匹配标准 AC；不要把部署协议误当成唯一因果。

## 核心原理

（据 ACT 原文 arXiv:2304.13705 §IV 与本页上文整理）

- **时域压缩：** 每 k 步观测一次、一次输出 k 步动作，有效决策时域缩小 k 倍，缓解模仿学习的复合误差，并能表达示范中的停顿等非马尔可夫行为。ACT 消融中 k 从 1 增至 100，4 种设置平均成功率 1%→44%。
- **时间集成：** 每步都查询策略，对同一时刻的多个重叠预测按 w_i=exp(−m·i) 加权平均，动作更平滑，无额外训练代价。
- **生成建模：** ACT 以 CVAE 吸收人类示范的随机性（测试时 z 取先验均值 0）；人类示范下去掉 CVAE 成功率 35.3%→2%。
- **后续机制解释（推断，见上文各来源）：** chunk 的收益可进一步拆为延迟观测条件化与隐式集成，不必等同于整段开环播放。

## 工程实践

- ACT 参考配置（原文附录 C/D）：ResNet18 + Transformer（编码器 4 层 / 解码器 7 层），k=100，β=10，lr 1e-5，batch 8，约 80M 参数，推理约 0.01 s，50 Hz 控制。
- 动作取绝对关节位置（L1 损失优于 L2，目标关节位置优于差分）。
- 部署侧的缓冲、异步执行与 fallback 见上文「设计时要注意什么」及 [VLA 真机部署指南](../queries/vla-deployment-guide.md)。

## 局限

- 原文自述：ACT 未学会拆糖纸（10 次 0 成功）与桌面平放小号密封袋；Thread Velcro「插入」子步骤仅 20%（原文 Table II 按子步骤读值，非整任务成功率）；硬件侧做不了多指协同、大力矩、需指甲的任务。
- chunk 过长会削弱反馈、环境变化后整段动作过期（见上文「Chunk 长度不能盲目变大」）；其余局限见「常见误区」。

## 继续阅读

- 原文通读归档：[ALOHA / ACT 通读](../../sources/papers/aloha_act_reading_arxiv_2304_13705_reading_teleop.md)
- [Receding Horizon 策略执行](../concepts/receding-horizon-policy-execution.md)、[ACT 论文实体](../entities/paper-act.md)、[VLA](./vla.md)

## 参考来源

- [Spec-WAM](../entities/paper-spec-wam.md) — 提前生成后用当期反馈核验，将块间复用和块内去噪加速分开。

- [sources/papers/imitation_learning.md](../../sources/papers/imitation_learning.md) — ACT / ALOHA / action chunking 的核心背景
- [sources/papers/diffusion_and_gen.md](../../sources/papers/diffusion_and_gen.md) — 生成式动作序列与长时域输出方式
- [sources/papers/humanoid_touch_dream.md](../../sources/papers/humanoid_touch_dream.md) — HTD 在人形接触丰富型操作中结合 action chunks 和 touch dreaming
- [sources/repos/xiaomi-robotics-0.md](../../sources/repos/xiaomi-robotics-0.md) — Xiaomi-Robotics-0：异步 VLA chunk 条件化与后训练技巧归档
- [Embodied-AI-Guide](../../sources/repos/embodied-ai-guide.md) — 具身智能能力栈与执行策略
- Zhao et al., *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware* — ACT 的代表性工作
- [sources/papers/defi_arxiv_2604_16391.md](../../sources/papers/defi_arxiv_2604_16391.md) — DeFI：2D 视频预测与 3D 动作推理拆分预训练，扩散适配器输出动作 chunk
- [sources/papers/taco_tactile_sensor_benchmark_arxiv_2605_21976.md](../../sources/papers/taco_tactile_sensor_benchmark_arxiv_2605_21976.md) — TacO：ACT + 模态特异触觉编码器的跨传感器基准
- [sources/papers/why_action_chunking_improves_bc_arxiv_2608_02547.md](../../sources/papers/why_action_chunking_improves_bc_arxiv_2608_02547.md) — arXiv:2608.02547 索引
- [sources/papers/why_action_chunking_improves_bc_corl2026.md](../../sources/papers/why_action_chunking_improves_bc_corl2026.md) — CoRL 2026：chunk 收益机制（Delay / RDE / 隐式集成）
- [SPD 论文归档](../../sources/papers/spd_corl_2026.md) — 历史条件化使短 chunk 可反应（CoRL 2026）
- [sources/courses/sergey_levine_diffusion_rl_robotics_simons_youtube.md](../../sources/courses/sergey_levine_diffusion_rl_robotics_simons_youtube.md) — Levine：扩散/flow 使大块 action chunk 成为连续控制默认接口
- [Legato 原文与源码精读归档](../../sources/papers/legato_arxiv_2602_12978.md) — RSS 2026：训练期流场动力学重塑实现流匹配动作块原生延续

## HMI 开源主表入口

[ACT](https://github.com/tonyzhaozh/act) 收录于具身智能研究室 [开源项目主表](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E5%BC%80%E6%BA%90%E9%A1%B9%E7%9B%AE%E4%B8%BB%E8%A1%A8.md)。

主表定位：条件 VAE + Transformer 一次预测动作块，时间集成平滑控制；低成本双臂采数与真机部署代码，是模仿学习常用基线。本库以本方法页为 ACT 详情节点，不另建 `act-aloha` 实体。

覆盖核对见 [HMI 开源项目主表覆盖索引](../queries/hmi-opensource-projects-coverage.md)。

## 关联页面

- [AnthroVLA](../entities/paper-anthrovla.md)：移动本体每块固定观测锚点，重表达承诺前缀并同步相位；区分坐标跳变与时间延迟。

- [ContrastFlow](../entities/paper-contrastflow.md)：冻结流策略，用高注意力视觉证据掩蔽增强条件化；负分支前向、掩码年龄与闭环延迟需一起验收。

- [S²Ctrl](../entities/paper-s2ctrl.md)：视觉锚点独立异步返回，5步边界才决定接管，配对统计救回/损害；位置任务增益不代替真机安全评测。

- [Reflex](../entities/nikitamounier-reflex.md)：每200ms重规划、未来20步双腕目标、实际执行前4步；作者公开原型和分析代码，未验证真机任务成功率。

- [SwiftRTC](../entities/paper-swiftrtc.md) — 保留 RTC 引导更新，冻结与动作无关的上下文梯度并重叠计算；分开验收端到端时延、动作失效和物理控制节拍。

- [OneFlow](../entities/paper-oneflow-action-generation.md)：复用不同噪声层的动作块，重规划 warm 一次批处理前向，需 H>E 且 reset 仍串行。

- [PipeKV](../entities/paper-pipekv.md) — 利用上一轮逐层 KV 与当前观测编码并行实现完整十步流匹配加速；不是执行端动作插值。

- [Diagnose Before You Distill](../entities/paper-diagnose-before-you-distill.md)：在改模型权重前先排查减去噪步导致的条件错配、引导强度和噪声端点问题。


- [用于实时工业操作的紧凑任务条件视觉动作策略](../entities/paper-liteva.md)
- [异步世界动作模型的云边接口学习](../entities/paper-leapbot-ce.md)

- [The Illusion of Success](../entities/paper-illusion-of-success.md)：当示范停顿覆盖整个动作执行窗口时，区分动作块冻结和任务示范本身成功。

- [From VLMs to VLAs](../entities/blog-srinivasan-from-vlms-to-vlas.md)：用 CPU 教学实验分开看块长、时延、控制频率和扰动后的响应。

- [FAR](../entities/paper-a-simple-world-action-model.md)：用冻结视觉特征作单次动作块回归，不需要逐步动作去噪。

- [DuoRT](../entities/duort.md)：快慢系统并行的推理框架，比较端到端延迟时需记录动作段执行配置。
- [PACE](../entities/paper-pace-progress-conditioned-execution.md)：把执行进度作为动作重规划条件；与只看固定动作块长度的策略对比。

- [减少跨专家融合仍能保持动作性能](../entities/paper-less-fusion-same-action.md)：下游适配时保留浅层跨专家注意力，探索机器人策略能否以更少融合维持近似性能。

- [SAVE-WAM](../entities/paper-save-wam.md)：把异步长块视作草稿，只提交验收过的短段，失败时撤销未执行后缀。

- [ELMO](../entities/paper-elmo-dynamic-action-chunking.md)：按语义动态分段动作，观察条件解码器与高层计划联合训练。

- [VLA-Rolling](../entities/paper-vla-rolling.md) — 复用未执行的动作 chunk 尾部，自适应重去噪

- [Discrete Forcing](../entities/paper-discrete-forcing.md) — 离散动作 token 建立 chunk 粗结构，连续分支一次精修，作为 VLA action-chunk 生成的低 NFE 实例。

- [Behavior Cloning](./behavior-cloning.md) — 动作块是对单步 BC 的时间窗扩展
- [Humanoid Transformer with Touch Dreaming](./humanoid-transformer-touch-dreaming.md) — action chunks + 未来触觉 latent 预测的人形操作实例
- [Behavior Cloning Loss](../formalizations/behavior-cloning-loss.md) — 动作块模型（如 ACT）所优化的底层损失函数形式
- [VLA](./vla.md) — VLA 在真机部署时常结合 action chunking
- [Xiaomi-Robotics-0](../entities/xiaomi-robotics-0.md) — 开源 VLA 的异步 chunk rollout 与后训练实例
- [ALOHA](../entities/aloha.md) — 经典的双臂遥操作硬件标杆
- [RoboTwin 2.0](../entities/robotwin.md) — 自动化数据生成平台
- [Query：VLA 真机部署指南](../queries/vla-deployment-guide.md) — 动作缓冲与异步执行
- [Query：VLA 与低级关节控制器融合架构](../queries/vla-with-low-level-controller.md) — VLA + WBC 的 action buffer 设计
- [Bimanual Manipulation](../tasks/bimanual-manipulation.md) — 双臂协调任务中常见 chunk 输出
- [TacO（触觉传感器操作基准）](../entities/paper-taco-tactile-sensor-benchmark.md) — ACT 作为跨模态触觉硬件评测骨干（chunk 64 / 执行 32）
- [ParcelStow](../entities/paper-parcelstow.md) — ACT 在 G1 包裹插入上的时间鲁棒性对照：标称 100%，\(r=2\) 仅 53%
- [Chronos](../entities/paper-chronos.md) — 把 action chunk 当广义坐标，经 IMLE 先验 + 二阶加速度桥精炼（arXiv:2606.30318）
- [πR²](../entities/paper-pi-r2.md) — 对 chunking flow 做本体感快通道 + 时延自适应日程，GR00T 约 25 Hz 闭环（arXiv:2607.26055）
- [Why Action Chunking Improves BC](../entities/paper-why-action-chunking-improves-bc.md) — CoRL 2026：Delay / RDE 机制消融与「训练≠必须 chunk 执行」
- [FlashVLA](../entities/paper-flashvla.md) — 流匹配 VLA 用交错噪声缓冲把 chunk 解码摊到时间轴上，修异步错配（arXiv:2608.27384）
- [Action Upcycling](../entities/paper-action-upcycling.md) — 训练-free 复用 chunk tail，速度波动门控减 policy call（arXiv:2609.34911，[已开源](https://github.com/star-kwon/action-upcycling)）
- [SmoothRL](../entities/paper-smoothrl.md) — 异步执行环内对冻结 VLA 做 value-gradient 在线 RL（arXiv:2608.29768；项目页已上线、仍未开源）
- [GlanceWAM](../entities/paper-glancewam.md) — WAM 动作块在潜空间 48 ms 解码，想象异步离环（arXiv:2608.23927）
- [TONAV](../entities/paper-tonav.md) — 位置–速度动作块稳住四足铰接接触（arXiv:2608.22296）
- [Revisiting Open-Loop Execution](../entities/paper-revisiting-open-loop-action-chunking.md) — arXiv:2608.15938：长 execution horizon 多因短上下文；够长 \(T_o\) 后 reactive 最优
- [BC Mysteries](../concepts/behavioral-cloning-mysteries.md) — 真机风格数据上开环 BC 可完胜逐步闭环；乱加历史不等于修好
- [SPD](../entities/paper-spd.md) — 灵巧真机：历史窗才能把 chunk 缩到 8 步且吃到仿真预训练（CoRL 2026）
- [AutoIntervene](../entities/paper-autointervene.md) — 对提议 chunk 做视觉–动作支持监控与双向自动接管（arXiv:2608.07065）
- [NestDex](../entities/paper-nestdex.md) — 内外层均用 chunk + 时间集成；瓶抓消融显示闭环适应接触、ensemble 降 jerk（arXiv:2608.13362）
- [ReflexVLA](../entities/paper-reflexvla.md) — 动态任务上钉死「大 chunk + 短执行地平线」；异步 chunk=8 / horizon=2（arXiv:2608.14379）
- [ARLI](../entities/paper-arli.md) — 异步 chunk 执行下延迟感知 RL 后训练；中间已承诺动作条件 DSRL（arXiv:2608.23831；确认未开源）
- [Video2DoorTraversal（论文实体）](../entities/paper-video2door-traversal.md) — ArticuACT 在 ACT chunk=100 上加机器人系 Plücker 与交互进度辅助头（arXiv:2608.20251；代码待发布）
- [WAM 实时异步部署](../entities/paper-wam-realtime-async.md) — 双臂 WAM 上对照 sync/async/blend/simple/infer/train（arXiv:2608.01880）
- [Real-Time Chunking](../entities/paper-real-time-chunking.md) — flow chunk 推理期 inpainting（arXiv:2506.07339）
- [Training-Time RTC](../entities/paper-training-time-real-time-chunking.md) — 训练期 prefix 条件化（arXiv:2512.05964）
- [REMAC](../entities/paper-remac.md) — masked chunk 训练（arXiv:2601.20130）
- [FutureRTC](../entities/paper-futurertc.md) — anticipatory adapter（arXiv:2607.24008）
- [Legato](../entities/paper-legato.md) — 训练期重塑流动力学与三段调度实现零 VJP 延续（arXiv:2602.12978，RSS 2026）
- [LeRobot](../entities/lerobot.md) — 内置 RTC 部署与 `lerobot-rollout`
- [Sergey Levine：表达力更强的连续动作策略](../overview/sergey-levine-diffusion-expressive-policies.md) — 生成式动作头如何使长 chunk 在实践上可行
- [滚动预测执行（Receding Horizon）](../concepts/receding-horizon-policy-execution.md) — DP 经典 RH vs ACT TE 一手对照
- [FluxVLA Engine](../entities/fluxvla-engine.md) — 工程平台侧的 chunk 执行：RTC + 加速推理后端 + 远程 GPU 服务

## 近期研究与实现

- [DirectAct：动作专家单次直接预测动作块](../entities/paper-directact.md)：保留高层模型提供的条件，让动作专家直接回归整块动作而不滚动去噪。
