---
type: concept
tags: [scaling-laws, data-engine, foundation-policy, machine-learning]
status: complete
updated: 2026-12-23
related:
  - ./bitter-lesson.md
  - ./open-x-embodiment.md
  - ../entities/paper-cores-scaling-embodiments.md
  - ../entities/paper-from-agi-to-asi.md
  - ../entities/paper-rynnbrain-1-1.md
  - ../entities/generalist-gen15-one-shot.md
  - ../entities/skild-s1.md
  - ../entities/generalist-gen1-thousand-hands.md
  - ../entities/dyna-2.md
  - ../entities/light-o1.md
  - ../entities/naturewill-natura-1.md
  - ../entities/paper-scaling-laws-neural-language-models.md
  - ../entities/openai-perplexity-and-intelligence.md
  - ../entities/paper-nymeria.md
  - ../entities/perceptron-isaac-05.md
  - ../methods/vla.md
  - ../methods/egoscale.md
  - ../concepts/world-action-models.md
  - ../methods/auto-labeling-pipelines.md
  - ../formalizations/foundation-policy-alignment.md
  - ../entities/humannet.md
sources:
  - ../../sources/blogs/sutton_bitter_lesson.md
  - ../../sources/blogs/generalist_gen15_one_shot.md
  - ../../sources/blogs/generalist_thousand_hands.md
  - ../../sources/blogs/dyna_2_million_hour_wam.md
  - ../../sources/papers/rl_foundation_models.md
  - ../../sources/papers/egoscale_arxiv_2602_16710.md
  - ../../sources/papers/rynnbrain_1_1_arxiv_2607_17977.md
  - ../../sources/papers/data_pyramid_embodied_manipulation_arxiv_2607_24744.md
  - ../../sources/blogs/skild_s1_in_context_learning.md
  - ../../sources/blogs/perceptron_isaac_05.md
  - ../../sources/sites/naturewill-natura-1.md
  - ../../sources/papers/humannet.md
original:
  - ../../sources/papers/egoscale_arxiv_2602_16710.md
  - ../../sources/papers/humannet.md
  - ../../sources/blogs/dyna_2_million_hour_wam.md
summary: "具身规模法则（Embodied Scaling Laws）探讨了具身智能模型中数据规模、模型参数量与下游任务泛化能力之间的幂律关系；含 EgoScale（~20k h）、Dyna-2（1M h 人→机跨具身）与 Perceptron Isaac 0.5（1M h 视频置换 teleop）等案例。"
---

# Embodied Scaling Laws (具身规模法则)

## 一句话定义

**具身规模法则（Embodied Scaling Laws）**：在机器人学习中，随着训练数据（演示轨迹、仿真经验）、模型参数量和计算资源的增加，模型在未见任务、未见物体和未见环境上的表现呈现出可预测的性能提升趋势（通常遵循幂律分布）。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |
| VLM | Vision-Language Model | 视觉-语言多模态理解模型，VLA 的上游 |
| VLA | Vision-Language-Action | 视觉-语言-动作多模态基础策略方向 |
| RT-2 | Robotics Transformer 2 | 将 web 规模 VLM 能力迁移到机器人控制的代表工作 |

## 为什么重要

- **区分「算力/数据扩张真正带来什么」**：在遥操作采集成本高企的现实下，判断加码人类视频、无动作视频、仿真轨迹还是真机示教，需要可测量的验证损失与任务成功率换算曲线，而非盲目堆数据集大小。
- **标定跨本体与数据金字塔配比**：直接决定基础策略预训练该把预算投向互联网 VLM、egocentric 人视频（EgoScale / HumanNet）还是真机多形态混合（Open X-Embodiment）。

## 核心原理

## 核心观察

在 NLP 和 CV 领域，Scaling Laws 已经得到了充分验证（如 GPT-4, Llama）。在机器人领域，**Open X-Embodiment** 等项目的研究表明，类似的规律同样存在：

1. **跨形态泛化**：在大规模混合数据集（来自不同机器人形态）上训练的模型，其表现优于仅在单一形态数据上训练的模型。
2. **数据多样性 vs 质量**：对于基础策略模型（Foundation Policies），数据的**多样性**（多样化的环境、光照、物体）往往比单一任务的高精度演示更重要。
3. **涌现能力**：当数据规模跨越某个临界点时，模型开始展现出零样本（Zero-shot）逻辑推理能力（如“拿起与水果颜色相同的方块”）。
4. **人侧视频监督的可预测缩放（案例）**：EgoScale 在 **1k–20k 小时** egocentric 人操纵轨迹上报告 **验证损失与数据规模近 log-linear**，并与 **真机灵巧后训练表现** 强相关（见 [EgoScale](../methods/egoscale.md)）；可与机器人日志 scaling 对照阅读，但 **指标域与任务族** 并不自动等价。
5. **人→机跨具身缩放（产业案例）**：[Dyna-2](../entities/dyna-2.md) 将人视频梯子推到 **1k–1M 小时**，在 **预训练零机器人数据、零对齐适配** 设定下报告 **零样本机器人离线指标** 与后训练真机归一化均值随小时数单调上升，并主张 **视频共训** 是跨具身幂律出现的必要条件；**闭源自报**，协议定义与 EgoScale（含对齐 mid-training）不同，宜对照读而非直接合并曲线。
6. **非均匀具身 scaling（案例）**：[RynnBrain 1.1](../entities/paper-rynnbrain-1-1.md) 在统一配方下对比 matched **Qwen3.5（2B→122B）**：一般认知双方随规模上升；**推理密集型认知** 上 RynnBrain 上升而 Qwen3.5 **负缩放**；**定位** 上最大 Qwen 仍低于最小 RynnBrain——说明 **显式空间/具身监督** 与 **参数缩放** 互补而非可替代。
7. **末端接口多样性（产业案例）**：[GEN-1 千手](../entities/generalist-gen1-thousand-hands.md) 主张在 **>50 万小时** 交互与 **~9k 末端变体** 上预训练同一基座，用 task-vector 权重更新度量「新手」新颖度；属 **闭源自报**，作多样性轴对照而非可复现定律拟合。
8. **预训练时长与适应成本（产业案例）**：[GEN-1.5](../entities/generalist-gen15-one-shot.md) 在 **8+ 月** 持续预训练后报告 **无显式 ICL 训练** 的 one-shot physical prompting 与 **1–10 梯度步** 适应；作者主张更多预训练使新任务适应趋近「可忽略」——**闭源自报**，与 EgoScale / Dyna-2 的指标域不同。
9. **ICL vs 语言 prompt（产业案例）**：[S1](../entities/skild-s1.md) 在同一数据/架构/算力下把预训练从 1k 推到 **100k 小时**：已见任务小数据语言 VLA 更好，未见任务上 ICL **66%** vs 语言 **9%**（约 7×）。读法是 **任务指定通道** 改变 scaling 斜率，不是另一条参数幂律；**闭源自报**。
10. **人类动作 pretraining → 跨本体适配（案例）**：[Light-O1](../entities/light-o1.md) 将 **internet human video** 预训练 token 预算 D 扩至 **120B（≈10 万动作小时）**，在 [Nymeria](../entities/paper-nymeria.md) / HIW-500 / LightBot 上报告 held-out **next-action loss** 与 **开环 MPJPE** 呈 **$L(D)=L_0+\alpha D^{-\eta}$** 幂律——协议对齐 [Kaplan LM scaling](../entities/paper-scaling-laws-neural-language-models.md)；**Preview 已开源**，完整 loco-manip 权重未公开。
11. **百万小时人类经验 + 灵巧手后训练（闭源预览）**：[Natura-1](../entities/naturewill-natura-1.md) 报告 50B MoE 在 1M 小时第一人称经验上预训练，并用有限真机数据适配 20-DoF 手；从约 44k 到 1M 小时的 teacher-forced 预测误差下降，**不应等同于任务成功率 scaling**。项目页未公开代码、权重或数据；跨硬件基线也非严格同构。
12. **仿真本体数量轴缩放（操作侧案例）**：[CORES](../entities/paper-cores-scaling-embodiments.md)（arXiv:2612.31577v1）把缩放变量从“数据小时/参数量”扩展到“**训练本体数量**”：从 50 款真机机械臂拟合分布并物理派生 8.6 万个仿真本体、140 万条示范，显式注入物理与控制参数条件化 $\pi_{0.5}$。仿真开门任务从 49 扩到 1,581 个本体时，未见本体成功率从 10% 单调升至 61%（未见饱和），并在三台未见真机上实现 71% 平均零样本成功率（`Code soon`，未发布代码与数据）。

## 宏观算力背景（与具身 scaling 的层级差）

DeepMind 技术报告 [*From AGI to ASI*](../entities/paper-from-agi-to-asi.md)（arXiv:2606.12683v3）在 **后 AGI** 情景下讨论 **有效算力 ~10×/年** 的历史复合增长，并强调 **并行实例、测试时算力与多智能体集体** 可能在单模型平台期后仍推高系统级能力，同时指出包含 **Evaluation Problem**（第 7 类）在内的七类阻力可能制约规模化红利。该叙事针对 **通用认知栈**，不替代本页的 **轨迹/参数/任务** 幂律；二者可对照阅读：宏观算力决定 **仿真集群、数据工厂与多机 fleet** 的上限，微观 embodied scaling 决定 **单位算力能换多少泛化**。

**通用模型 loss 与能力的关系（新材料）：** OpenAI 首席科学家 Jakub Pachocki 的 [Perplexity and Intelligence（2026）](../entities/openai-perplexity-and-intelligence.md) 把固定内部代码留出集 log-PPL 作为长期预训练能力跟踪信号，并建议与安全评估绑定。文中 GPT-3.5、GPT-4 等内部损失数字**不是**具身 VLA / WAM 的 action loss 标尺，也不能直接预测真机成功率；本页仅借鉴「预训练指标与下游能力分开记录」的测量逻辑。

## 机器人领域的特殊挑战

不同于互联网文本，具身数据的 Scaling 面临物理瓶颈：

- **数据稀缺性**：真实机器人轨迹采集成本极高。
- **维度灾难**：机器人动作空间复杂，且存在时序强耦合。
- **Sim2Real 效率**：仿真数据虽然易于 Scaling，但其多样性受限于物理引擎的建模能力。

## 解决路径：数据引擎 (Data Engine)

为了满足 Scaling Laws 的需求，行业正在从“人工采集”转向“**自动数据工厂**”：
- **生成式增强**：利用 [Generative Data Augmentation](../methods/generative-data-augmentation.md) 扩充长尾数据。
- **自动标注**：利用 VLM 自动为原始轨迹添加语义标签。
- **基础模型引导**：利用已有的 VLA 模型作为专家，在仿真中自动收集海量负样本。
- **视频置换遥操作（开源对照）：** [Perceptron Isaac 0.5](../entities/perceptron-isaac-05.md) 在固定 80:30:30 通用:ego:UMI 混合物上报告：通用视频从 1k h 升到 1M h，达到 held-out 动作损失 2.50 所需 teleop 从约 **5.9k h → 28 h**（**210×**）。与 [Dyna-2](../entities/dyna-2.md) 的闭源 1M h ego 缩放对照：Isaac 给的是 **开源代码 + teleop 置换等高线**，不是人→机零样本 WAM 幂律。

## 工程实践

- **把「验证损失曲线」和「闭环真机成功率」分开看：** 如 EgoScale 在 1k–20k h 人视频验证集呈 log-linear 下降且关联灵巧后训练表现，而 teacher-forced 误差下降（如 Natura-1）不能自动等效真机成功率；工程上应在固定小规模真机探针任务上同步测闭环。
- **固定架构与下游配方再扫数据比例：** 借鉴 HumanNet 对固定 LingBot-VLA 做受控预训练配比对比的方法，先锁定评测种子与控制周期，再测人视频对真机示教小时数的置换比。

## 机制与关系图

```mermaid
flowchart LR
    Data["异构数据引擎: 第一人称人视频 + 通用视频 + 仿真增强 + 真机遥操作"] --> Pre["规模化跨本体预训练与空间/动作对齐"]
    Pre --> Scale["缩放效应观察: 验证损失呈幂律下降, 跨形态泛化与遥操作置换比提升"]
    Scale --> Adapt["下游后训练或上下文适应 (微调 / ICL)"]
    Adapt --> Eval["独立闭环评测: 严格区分离线预测损失与真机任务成功率"]
```

## 局限与风险

- **指标域与协议不可直接拼接：** 不同团队（EgoScale、Dyna-2、Isaac 0.5、GEN-1.5）各自采用验证损失、MPJPE、teacher-forced 误差或内部归一化成功率，不能将闭源自报数字直接画在同一条幂律上。
- **硬件多样性瓶颈未自动消失：** 跨本体预训练若不对齐相机视角、自由度拓扑与动作尺度（参见 [具身数据金字塔综述](../entities/paper-data-pyramid-embodied-manipulation.md)），堆大预训练仍会在未见构型和精细接触控制上撞墙。

## 关联页面
- [The Bitter Lesson](./bitter-lesson.md) — 宏观方法论：可扩展 search/learning vs 人类先验
- [具身数据金字塔综述](../entities/paper-data-pyramid-embodied-manipulation.md) — 五层数据生态 × 六维属性的类目级坐标系；数据配方的「该扩哪一层」决策入口
- [VLA (Vision-Language-Action Models)](../methods/vla.md)
- [RynnBrain 1.1](../entities/paper-rynnbrain-1-1.md) — 统一配方下相对 Qwen3.5 的非均匀具身 scaling
- [EgoScale（人视频规模预训练 VLA）](../methods/egoscale.md)
- [Dyna-2（百万小时 WAM 跨具身缩放）](../entities/dyna-2.md) — 闭源 1M h 人→机缩放主张
- [Light-O1](../entities/light-o1.md) — 人类动作 pretraining Transfer Scaling Law（Nymeria / HIW-500 / LightBot）
- [Kaplan Scaling Laws](../entities/paper-scaling-laws-neural-language-models.md) — LM 幂律方法论原典
- [Perplexity and Intelligence（OpenAI 2026）](../entities/openai-perplexity-and-intelligence.md) — 内部 log-PPL 趋势与能力/安全边界；不跨域套用阈值
- [Nymeria Dataset](../entities/paper-nymeria.md) — egocentric 人类 motion scaling 探针
- [HumanNet](../entities/humannet.md) — 固定 LingBot-VLA 与下游后训练，仅换持续预训练数据：约 1000 h egocentric 人视频在验证损失上逼近或部分优于约 100 h 真机数据（arXiv:2605.06747）
- [Perceptron Isaac 0.5](../entities/perceptron-isaac-05.md) — 开源 1M h 通用视频置换 teleop（210×；权重入库日未齐）
- [Natura-1（Nature Will）](../entities/naturewill-natura-1.md) — 百万小时人类经验与灵巧手后训练的闭源研究预览
- [World Action Models](./world-action-models.md) — Dyna-2 所属 Joint WAM 族谱
- [GEN-1.5 一次示范学习](../entities/generalist-gen15-one-shot.md) — 预训练规模与 one-shot / 极少步适应
- [S1（Skild）](../entities/skild-s1.md) — ICL vs 语言条件 VLA 的未见任务 scaling 分叉
- [GEN-1 千手（跨末端多样性）](../entities/generalist-gen1-thousand-hands.md) — 闭源产业多样性轴对照
- [CORES（仿真本体数量缩放）](../entities/paper-cores-scaling-embodiments.md) — 操作侧训练本体数量缩放（49→1,581→86K）与显式物理/控制条件化
- [自动化标注流水线](../methods/auto-labeling-pipelines.md)
- [基础策略对齐](../formalizations/foundation-policy-alignment.md)

## 参考来源
- [The Bitter Lesson 原始资料](../../sources/blogs/sutton_bitter_lesson.md) — Sutton 2019 scaling 方法论（宏观层对照）
- [Dyna-2 研究长文摘录](../../sources/blogs/dyna_2_million_hour_wam.md)
- Padalkar, A., et al. (2023). *Open X-Embodiment: Robotic Learning at Scale*.
- Brohan, A., et al. (2023). *RT-2: Vision-Language-Action Models Transfer Knowledge from Web to Robots*.
- [EgoScale 论文摘录（arXiv:2602.16710）](../../sources/papers/egoscale_arxiv_2602_16710.md) — 人视频小时数与验证损失 / 真机表现联动的案例材料
- [From AGI to ASI 论文摘录（arXiv:2606.12683）](../../sources/papers/agi_to_asi_arxiv_2606_12683.md) — 有效算力与集体 scaling 的宏观框架
- [RynnBrain 1.1 论文摘录（arXiv:2607.17977）](../../sources/papers/rynnbrain_1_1_arxiv_2607_17977.md) — 具身 vs 通用 VLM 的非均匀 scaling 案例
- [GEN-1.5 博客归档](../../sources/blogs/generalist_gen15_one_shot.md) — one-shot physical prompting 产业样本
- [S1 博客归档](../../sources/blogs/skild_s1_in_context_learning.md) — ICL vs 语言 prompt 的内部 scaling 对照
- [GEN-1 千手博客归档](../../sources/blogs/generalist_thousand_hands.md) — 多末端多样性 scaling 产业样本
- [Isaac 0.5 博客归档](../../sources/blogs/perceptron_isaac_05.md) — 无动作视频小时置换 teleop 的开源对照
- [Natura-1 官方项目页归档](../../sources/sites/naturewill-natura-1.md) — 百万小时人类经验与灵巧手后训练的厂商研究预览
- [HumanNet 论文摘录（arXiv:2605.06747）](../../sources/papers/humannet.md) — 人视频 vs 真机小时的受控预训练对照
- [CORES 论文归档（arXiv:2612.31577）](../../sources/papers/cores-scaling-embodiments-arxiv-2612-31577.md) — 操作侧仿真本体数量缩放与显式本体条件化

## 推荐继续阅读

- [具身数据金字塔综述](../entities/paper-data-pyramid-embodied-manipulation.md)
- [EgoScale](../methods/egoscale.md)
- [HumanNet](../entities/humannet.md)
