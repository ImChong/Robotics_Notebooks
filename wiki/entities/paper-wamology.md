---
type: entity
project_id: paper-wamology
arxiv: "2612.29375"
project: https://research.nvidia.com/labs/srl/projects/wamology/
status: complete
updated: 2027-01-02
tags: [robotics, generative-world-models, imitation-learning]
summary: "在统一训练与评测协议下拆分视频预训练、视频监督、未来条件、动作耦合与感知表征的作用。"
original: ../../sources/papers/paper-wamology.md
sources:
  - ../../sources/papers/paper-wamology.md
  - ../../sources/sites/wamology-nvidia.md
related:
  - ../methods/generative-world-models.md
  - ../methods/imitation-learning.md
  - ../concepts/world-action-models.md
  - ./paper-fast-wam.md
  - ./robolab.md
  - ./paper-rcl-ref-aa9c28fbf4242ea03696-droid-a-large-scale-in-the-wild-robot-manipulati.md
authors:
  - "Elie Aljalbout"
  - "Moritz Reuss"
  - "Alperen Degirmenci"
  - "Jenai Xuning Yang"
  - "Yashraj Narang"
  - "Fabio Ramos"
---

# WAMology：世界动作模型的受控设计对照 / WAMology: What Matters in World Action Modeling

**一手资料：** [论文 v1](https://arxiv.org/abs/2612.29375v1) · [PDF](https://arxiv.org/pdf/2612.29375v1) · [NVIDIA 项目页](https://research.nvidia.com/labs/srl/projects/wamology/index.html) · [六轴对照](https://research.nvidia.com/labs/srl/projects/wamology/design-axes.html) · [实验与计算量](https://research.nvidia.com/labs/srl/projects/wamology/experiments.html)。NVIDIA Seattle Robotics Lab；Elie Aljalbout 与 Moritz Reuss 共同一作，Alperen Degirmenci、Jenai Xuning Yang、Yashraj Narang、Fabio Ramos。2026-12-17 arXiv v1，代码及权重尚待发布（12 月 24 日核对）。

> 署名核对（2027-01-02）：[arXiv:2612.29375v1 作者元数据](https://arxiv.org/abs/2612.29375v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

在统一训练与评测协议下拆分视频预训练、视频监督、未来条件、动作耦合与感知表征的作用。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
| --- | --- | --- |
| WAM | World Action Model | 融合未来预测和动作建模 |
| VAE | Variational Autoencoder | 将视频压缩为用于预测的潜状态 |
| OOD | Out of Distribution | 指超出训练分布的评测条件 |

## 为什么重要

一个几乎满分的基准给改进留下的空间很小。把同一项消融拿到更难的分布外任务再测，才能发现组件是不是只在困难条件下有用。

## 方法与核心原理

同一框架替换单项设计，在不同训练数据和评测分布上报告结果；将饱和的近分布基准与跨本体、分布外及真机试验并列。

```mermaid
flowchart TD
  N0["固定训练与评测协议"] --> N1
  N1["逐项改变世界动作模型组件"] --> N2
  N2["分别评测近分布及跨分布"] --> N3
  N3["组合有效配置并复验"]
```

### WAMology-1：具体输入、输出与频率

主配方采用预训练 Wan 2.1 1.3B 视频 DiT、冻结 RynnBrain 1.1 2B VLM、8 倍空间 VAE、稀疏观测历史与 MoT（也可用 Action Image）。1.3B 指视频骨干，而非包含 VLM、动作专家、文本编码器在内的整套系统总参数。DROID 配方见 §3、§5.6、附录 B/C.3、表 5、22、23：

| 接口 | DROID / WAMology-1 |
| --- | --- |
| 视觉 | 外部左相机和腕部相机各 192×320，拼成 192×640；真机布置有两外部相机与腕部相机，但策略视觉训练用上述两路 |
| 历史 | 首帧加截至当前的 8 帧，每隔 1 s；因果 VAE 打包成 3 个干净 latent，每 latent 480 token，共 1440 |
| 条件 | UMT5 文本与当前 8D 本体状态（7 个关节 + 夹爪）；冻结 RynnBrain 四层特征融合，经零初始化交叉注意力接入每隔一层的视频 DiT |
| 未来 | 12 个预测帧，每隔 0.2 s（5 Hz），变成 3 个未来 latent ×480 token；联合 flow matching 去噪 |
| 动作输出 | 36×8；7 个关节目标相对当前块起始状态的位移 + 1 个二值夹爪命令；15 Hz 动作序列、2.4 s 预测长度 |
| 执行 | 历史版实际先执行 15 步（1 s），无历史版 24 步（1.6 s），之后重新观测与规划；真实实验同步等待推理，频率不等于连续的 15 Hz 控制环或电机 PD |
| 训练 | DROID 过滤版 54,885 条训练轨迹（另留 2,889 验证），259.5 h 可用时间步；连续窗口筛选后 54,879 条、256.7 h。人类/网络视频预训练不计入机器人数据 |

MoT 动作专家 15 层，每个动作层与视频 DiT 的偶数层共享非对称注意力；动作可读视频而视频不读动作。Action Image 则在视频 latent 中平铺动作块，未增添动作 DiT。训练目标是视频与动作的联合流匹配；DROID 表 5 损失权重分别 1.0、0.25。推理不必将视频 latent 解码为 RGB。冻结 VAE、UMT5 与 RynnBrain 结果每个动作块计算一次，去噪各步复用。

```mermaid
flowchart LR
  A["双相机 + 9 帧稀疏历史"] --> B["Wan VAE: 3×480 clean token"]
  T["指令"] --> E["UMT5 / RynnBrain"]
  P["8D 本体反馈"] --> D["视频 DiT + MoT 动作专家"]
  E --> D
  B --> D
  D --> F["3×480 未来 latent"]
  D --> C["36×8 动作"]
  C --> X["15 步后重新观测"]
  X --> A
```

## 评测与对比

作者报告超过 200 个策略、300 万次评测滚动。DROID 训练在 RoboLab-120 零样本评测中，完整模型 38.4%，同时去掉未来条件和视频损失为 2.6%；标准 LIBERO 上的差异小得多。

### 六轴受控设计实验（作者结果）

| 设计轴 | 关键对照与解释 |
| --- | --- |
| 世界建模 | RoboLab-120：完整 38.4%；无视频预训练但保留视频监督及未来条件 17.8%；保留视频监督而动作头只读上下文 13.9%；再去视频监督 2.6%；全部去掉 3.3%。标准 LIBERO 完整 98.3% 对 95.4%。不是单项视频损失消融造成 35.8 个百分点总降幅。 |
| 视频动作耦合 | Action Image、Fused Token、Token Sequence、MoT、Intermediate 的跨组均值差仅 2.1pp；同 H100 编译推理 148–230ms/块。SimpleWAM 同时无未来及视频损失，23.0% 跨组均值、RoboLab-120 1.3%；不能把它当作单独结构变更。 |
| 冻结 VLM | MoT 在 RoboLab-120 从 32.0% 到 42.8%，同一 RynnBrain 微调 VLA 为 17.6%；训练 FLOPs 增 5–6%，H100 编译延迟增 57–65ms；重用训练指令的评测无同等收益。 |
| 模型容量与空间 token | 从头训练 1.3B/480 token 与 5B/120 token 同为 16.2%；预训练 1.3B 由 480 降至 120 token，46.5% 降至 32.7%。5B 插值放大至 480 token 只到 42.9%，投入 124.0 对 41.2 TFLOPs/样本。 |
| 预测目标 | 5B 从头训练，DINOv2 相对 Wan VAE latent：RoboLab-120 31.5% 对 17.9%，MolmoSpaces 35.2% 对 28.9%；1.3B RoboLab-120 三种子差异无显著结论。线性探针的跨域几何可读性支持机制解释，不构成因果证明。 |
| 序列设计 | 稀疏历史令 RoboLab-40 的 Action Image 空抓从每集 4.4 降至 2.1，MoT 3.9→2.2；增加 51–59% 训练 FLOPs。未来预测单种子 sweep 的 2.4 s（3 latent，stride 3）RoboLab-40 55.0% 最佳，不是所有机器人通用最佳值。 |

### 组合配方与真实机器人结果

- RoboLab-120：MoT 最佳 checkpoint（seed 43，50k）1198/2400 = 49.9%，不是三种子均值；60k 三种子 45.4%。最佳外部对照 Praxis-1 46.2%。
- MolmoSpaces：九任务宏平均 53.6%，8,915 episode；CommonSense 七 split（6,500 episode）MoT 26.2%，未测缺公开抓取标注的 Pick with Affordance；网页另报告 Action Image 27.7%，分别标明模型。DROID 训练，不使用上述评测训练数据。RoboDojo 是独立数据训练、无冻结 VLM；官网 Action Image 24.1%、MoT 22.0%，Verified 2,100 episode、双种子。部分外部榜单早于 Verified，不等同条件。
- 真机 Franka：八任务每项 20 个相同起始条件，各策略运行顺序事先随机；128/160（80.0%），DreamZero 71.3%，Cosmos 3-Nano 61.9%，无历史 60.6%，π0.5 46.3%。搅拌 16/20 对 2/20，但与无历史模型的执行长度及 checkpoint 不同；毛巾折叠反而 15/20 对 20/20。倒豆子 17/20 是至少倒入 80% 的二值成功，不等于表 13 平均倒入比例 84.8%。
- 同步 GB300 平均单动作块推理 237ms，DreamZero 1974ms、Cosmos 3-Nano 399ms、π0.5 17ms（论文表 4）；这不是 4.22Hz 的闭环更新率，因为推理后还有实际动作执行。H100 编译 B1、四去噪/完整 clip 编码 365ms、20.7GiB；两去噪/仅 context 编码的低延迟设置 208ms，不等于上述真机方案。论文 §4.4 明确真机四步，官网实验 latency 面板把部署设置描述为两步，按论文真机表条件为准并保留这个描述差异。
- 15× 是作者按 6NT 估算的机器人阶段 backbone FLOPs，2.5 对约 38 ZFLOPs；不计基础视频预训练、冻结编码器、动作头、attention，不是实际训练耗时或者总能耗。论文表 23 的 1.42B 可训练视频骨干另有约 0.25B 动作专家。

### 原文补充核对

图 4 / 附录 D.1：RoboLab-120 的完整设定 38.4%，保留视频损失但只给动作头上下文 13.9%，在相同上下文接口下再去掉视频损失 2.6%，不可把总差都归给视频损失。语义和视角不是同一种扰动：仅上下文在 LIBERO Plus/PRO/MAX 新相机子集反而高 6.6/18.7/3.8 个百分点。表 4 真机历史版本 80.0% 对 60.6%，但每块执行 15 对 24 步；附录表 17 的同为 15 步仿真对照才固定了动作长度。

## 结论

**未来预测和视频监督的贡献随数据与测试分布而变，应在受控条件下逐项衡量。**

1. 先只改动作头能读取的信息，再固定这个接口比较保留和去掉视频损失。RoboLab-120 的 38.4%、13.9% 和 2.6% 对应这三个设定。
2. 分别报告饱和的近分布基准、变化指令和新相机视角。同一种未来条件在不同扰动下可能产生不同收益。
3. 比较真机模型版本前，对齐每个动作块执行的步数。表 4 的两项结果分别来自每块执行 15 步和 24 步的设置，附录表 17 提供同为 15 步的仿真对照。

## 工程实践

先固定评测任务与对照配置，分别保存策略和执行环境版本，再按论文的统计口径对照数据。

## 源码运行时序图

**不适用**。论文说明将发布代码和模型。截至 2026-12-24，官方项目页尚未列出可运行入口。[WAMology 项目页](https://research.nvidia.com/labs/srl/projects/wamology/)

## 局限

不能从单个基准推断视频分支普遍无用或普遍必要；表中结果的前提包括数据、表征、观察视角和相同的训练协议。研究主要单轴改变，不能直接相加；Wan 骨干最多 5B、至多 350 h 单一机器人数据，尚不确定能否扩展到 Wan 14B 和多本体大规模共训。项目页交互配置器仅复用已有结果，未测试组合不生成新的成功率。选优 checkpoint、不同动作执行长度、异版本 baseline 必须分开比较。

## 关联页面

- [Generative World Models](../methods/generative-world-models.md)
- [Imitation Learning](../methods/imitation-learning.md)
- [World Action Models](../concepts/world-action-models.md) · [Fast-WAM](./paper-fast-wam.md)：结合 DROID 与饱和 LIBERO 结果理解未来条件的适用边界。
- [RoboLab](./robolab.md) · [DROID 数据集](./paper-rcl-ref-aa9c28fbf4242ea03696-droid-a-large-scale-in-the-wild-robot-manipulati.md)：避免把 real-to-sim 测试数据当作训练数据。

## 参考来源

- [原文核对记录](../../sources/papers/paper-wamology.md)
- [官方互动项目与实验资料核对](../../sources/sites/wamology-nvidia.md)

## 推荐继续阅读

- 对照图 4 和附录 D.1 的条件消融，以及附录表 17 的动作块长度对照。[作者原文 v1](https://arxiv.org/abs/2612.29375v1)
