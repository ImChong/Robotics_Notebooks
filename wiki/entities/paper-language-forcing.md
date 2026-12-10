---
type: entity
project_id: language-forcing
tags: [paper, pku, humanoid, loco-manipulation, world-action-model]
status: complete
updated: 2026-12-10
arxiv: "2610.23894"
summary: "用冻结 VLM 离线描述任务进度和可能的下一步，对齐动作条件下的未来视觉中间特征；保留全身 WAM 的原有动作推理路径。"
original: ../../sources/papers/language_forcing_arxiv_2610_23894.md
sources:
  - ../../sources/papers/language_forcing_arxiv_2610_23894.md
  - ../../sources/sites/language_forcing.md
related:
  - ../concepts/world-action-models.md
  - ../tasks/loco-manipulation.md
  - paper-humanoidarena.md
  - paper-worldscape-policy-2.md
title_en: "Language-Forcing: Advancing Humanoid Loco-Manipulation via Semantic Alignment of Whole-Body World Action Models"
---

# Language-Forcing：用语言语义对齐训练全身世界动作模型

**Language-Forcing: Advancing Humanoid Loco-Manipulation via Semantic Alignment of Whole-Body World Action Models** · Yanjun Li 等 · [arXiv:2610.23894v1](https://arxiv.org/abs/2610.23894v1)

## 一句话定义

Language-Forcing 在训练期教全身 WAM 关注与任务进度相关的变化（如手已接触把手），而不是让部署时的机器人生成或理解一段额外的未来描述。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| LF | Language Forcing | 本文新增的语言辅助监督 |
| WAM | World Action Model | 联合学习动作与未来观测的模型 |
| VLM | Vision-Language Model | 离线看图并写出语义目标的冻结教师 |
| MoT | Mixture of Transformers | 此处为视觉与动作专家组成的骨干 |
| SR | Success Rate | 按评测协议计数的任务成功率 |

## 为什么重要

[世界动作模型](../concepts/world-action-models.md) 的视觉损失容易把大幅视角变化当成主要变化，却未必突出手碰到把手这种小而关键的事件。对[移动操作](../tasks/loco-manipulation.md)，站位、身体姿态、接触和物体状态共同决定下一步，不宜仅用画面还原质量替代闭环任务成功。

## 主要技术路线（核心机制）

1. **从配对观察提取语言目标。** 50 Hz 轨迹的当前帧和第 48 步后的真实观测相距 0.96 秒，配合任务指令送给冻结 Gemma 4 12B。教师描述已看到的进度，以及观测终点之后可能的变化。冻结 UMT5 对两段文本编码、平均非填充 token 后缓存 4096 维目标。
2. **对齐未来视觉特征，不改任务指令。** 视觉未来 token 可看状态、参考帧、动作与未来视觉 token；动作 token 不读未来视觉流。对齐只池化第 22 号块（零基）的未来视觉 token，再投影并最小化余弦距离。原动作和视觉 flow matching 损失及四元数正则仍保留，LF 默认权重 1.0。
3. **动作路径单独部署。** 输入当前图像、本体状态及任务指令条件；生成动作块给 SONIC。移除教师、目标文本编码/缓存、对齐投影和未来视觉 rollout，不移除任务指令条件或当前图像编码。

### 流程总览

```mermaid
flowchart TD
    PAIR["训练轨迹：当前图像、0.96 秒后观测与任务指令"] --> TEACHER["离线冻结 VLM：可见进度与可能后续"]
    TEACHER --> CACHE["冻结 UMT5 编码并缓存语义目标"]
    DATA["训练窗口：状态、参考图像、带噪动作及视频 latent"] --> EXPERTS["双专家：未来视觉读动作，动作不读未来视觉"]
    EXPERTS --> ALIGN["池化和投影第 22 号块未来视觉 token"]
    CACHE --> LOSS["余弦对齐损失"]
    ALIGN --> LOSS
    EXPERTS --> FLOW["动作与视觉 flow 损失、四元数正则"]
    LOSS --> TRAIN["联合优化"]
    FLOW --> TRAIN
    TRAIN --> ACT["部署：保留动作路径"]
    OBS["当前图像、状态与任务指令"] --> ACT
    ACT --> SONIC["输出全身动作块并交给 SONIC 跟踪"]
```

## 工程实践

- **先验收离线抽样。** 对一个任务抽查缓存的 episode、起始帧和提示版本，记录提前猜中、看错对象与关键接触遗漏。不可把同任务的文本跨轨迹互换，也不可把教师对观测之外的推测当成真实标签。
- **核对 35D 接口。** 29 个关节参考位置、4 维根姿态四元数、2 个手命令；不直接回归根的平移和高度。基准观测缺手状态，状态端手槽补零。更换跟踪器前应分别检查关节顺序、根四元数约定与接触时序。
- **分别测三个时间量。** 附录 A.7 在 RTX 4090 上以 KV 缓存及量化测得平均 91 ms 输入到动作块；预测 48 步，执行 20 步再请求，50 Hz 参考命令对应名义 0.4 s 重规划。三者不等于关节伺服周期。
- **源码运行时序图：不适用。** [项目入口记录](../../sources/sites/language_forcing.md) 尚无可核对的官方运行入口，上图是论文训练机制，不是源码调用轨迹。

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 项 | 核对结果 |
| --- | --- |
| 机构 | 北京大学（Peking University） |
| 版本 | 2026-09-28 提交，arXiv v1 |
| 基座 | GigaWorld-Policy 0.5，视觉/动作双专家，增加人形输入和输出适配 |
| 任务 | HumanoidArena 七项仿真；Unitree G1 五项真机任务 |
| 公开情况 | 原文和实施附录可读；截至 2026-11-29，论文项目入口返回 404，未核实本工作的可运行源码、训练缓存或策略权重 |

## 实验与评测

| 设置 | 作者报告 | 核对口径 |
| --- | --- | --- |
| HumanoidArena（表 1） | LF 79.17%，同 WAM 无 LF 68.39%，GR00T N1.7 为 69.70% | 七任务等权；每方法 1,680 次，含基础、光照、语义外观或干扰、执行位置变化四种模式 |
| 文本消融（图 4） | 比同观察的未来画面描述高 5.60 个百分点；正确配对比同任务跨轨迹打乱高 15.95 个百分点 | 能否描述当前转移，比重复任务目标更重要 |
| 轨迹规模（表 3） | 70% 训练示范加 LF 为 69.64%，无 LF 用全量为 68.39%；满量时 LF 为 79.17% | 仅适用于此基准与固定 50K 更新，不是跨任务的普遍省数据比例 |
| G1 真机（表 4） | 同 WAM 53.33%→71.33%，五项任务均有提升 | 每任务 200 条真机示范与 30 次测试，每方法 150 次；是在仿真模型上继续真机训练，不是零样本 |

整体均值并不等于每项最优：例如 P&PBox 的 74.58% 低于表中 LingBot-VA 的 77.92%，Boxing 也未取得最高分。

## 结论

**Language-Forcing 说明过渡级语义可以补足全身 WAM 的视觉预测，而无需把大教师放进机器人在线控制回路。**

1. 先做同骨干、同数据、同训练预算的 LF 消融，再讨论跨架构排行榜。
2. 将正确匹配与同任务打乱设为成对对照，把语言目标与条件输入分开记录。
3. 保留可观测中间帧；只增加语言监督不能替代真实运动变化。
4. 用完整任务成功、失败原因和动作块延迟分别验收，不以局部动作或可视化替代。

## 与其他工作对比

- [GigaWorld-Policy 0.5](paper-sa-2607-13960-gigaworld-policy-0-5-a-faster-and-stronger-wam-e.md) 是动作中心的基座；本文的主要横轴是在相同骨干上增加过渡语义目标，而不是替换部署求解器。
- [Spatial Forcing](paper-rcl-ref-0f2536c81a1992e3c3b8-spatial-forcing-implicit-spatial-representation.md) 对齐空间/几何表征，Language-Forcing 对齐带动作条件的未来视觉分支与任务进度语义。
- [WorldScape Policy 2.0](paper-worldscape-policy-2.md) 使用事件描述监督规划并组织记忆；Language-Forcing 把重点放在短窗口的动作条件监督，不增加线上事件记忆检索。

## 局限与风险

- 匹配训练与消融使用固定训练种子；多 rollout 种子不等于重复训练，不宜推断跨训练种子方差。
- 教师根据两张图描述变化，遮挡、接触力和因果过程并未直接量测；离线标注仍耗额外算力。
- 真机覆盖一个 G1 平台的五任务，公开资料尚不足以独立复现作者结果。

## 关联页面

- [HumanoidArena 基准](paper-humanoidarena.md)
- [人形移动操作](../tasks/loco-manipulation.md)
- [世界动作模型](../concepts/world-action-models.md)
- [人形移动操作纵深 Stage 4](../../roadmap/depth-loco-manipulation.md)
- [WAM 纵深 Stage 3](../../roadmap/depth-wam.md)

## 参考来源

- [论文全文与核对记录](../../sources/papers/language_forcing_arxiv_2610_23894.md)
- [官方项目入口与开放范围](../../sources/sites/language_forcing.md)

## 推荐继续阅读

- [arXiv 附录 A：训练、部署与对照协议](https://arxiv.org/html/2610.23894v1#A1)
