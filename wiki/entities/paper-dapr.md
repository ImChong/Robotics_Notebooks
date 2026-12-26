---
type: entity
project_id: dapr
title: "Density-Aware Policy Adaptation for Reference-Guided Whole-Body Loco-Manipulation"
tags: [paper, humanoid, whole-body-control, loco-manipulation, residual-learning, reinforcement-learning, hit]
status: draft
updated: 2026-12-25
arxiv: "2612.32859"
summary: "DAPR 通过交互历史估计物体密度，以 FiLM 调制全身参考跟踪，并用反事实监督训练身体区域依赖预测和残差策略；七任务 Isaac Gym 仿真已见/未见密度平均成功率64.90%/62.81%，补充材料尚待核验。"
related:
  - ../tasks/loco-manipulation.md
  - ../methods/residual-policy-learning.md
  - ./paper-bfm-15-intermimic.md
  - ./paper-resmimic.md
  - ./paper-loco-manip-161-109-falcon.md
sources:
  - ../../sources/papers/dapr_arxiv_2612_32859.md
original:
  - ../../sources/papers/dapr_arxiv_2612_32859.md
---

# DAPR：密度感知的参考引导全身移动操作

## 一句话定义

从近期交互历史辨识物体密度，并学习哪些身体区域应忠于参考、哪些可放松，让人形全身策略在搬运不同重量的同形物体时既适应动力学，也修正不合适的示范约束。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| DAPR | Density-Aware Policy Adaptation for Reference-Guided Whole-Body Loco-Manipulation | 密度条件执行与区域参考依赖适配 |
| HOI | Human–Object Interaction | 人与物体同步参考 |
| GRU | Gated Recurrent Unit | 交互历史时序编码 |
| FiLM | Feature-wise Linear Modulation | 条件化特征缩放和偏移 |
| DR | Domain Randomization | 训练时随机化密度 |
| SR | Success Rate | 完整参考时域成功回合比例 |
| RC | Reference Coverage | 至少一次成功的参考-密度条件比例 |

## 核心信息

| 项目 | 信息 |
|---|---|
| 机构 | 哈尔滨工业大学（Harbin Institute of Technology） |
| 作者 | Feifan Liu、Yongyan Wen、Peng Liu、Siyuan Li |
| 版本 | arXiv:2612.32859v1，2026-12-20 |
| 数据与环境 | OMOMO 人物交互示范；InterMimic 的 Isaac Gym 环境 |
| 验收 | 9页主文及图表已读；主文引用的必要补充材料未获得，草稿保留 |
| 开源 | 截至2026-12-25 未找到作者官方 DAPR 项目页、运行源码、模型权重 |

## 为什么重要

同样的外形和参考动作并不能确定物体质量。空箱按重箱的全身发力方式可能破坏协调；重箱按轻箱的轨迹也可能无法同步跟踪物体。DAPR 区分执行动力学失配与参考约束失配，而非认为一条预训练跟踪策略加密度输入即可解决两者。

## 流程总览

```mermaid
flowchart TB
  subgraph OFF["离线训练"]
    HLAB["多密度交互历史与真实密度标签"] --> EST["GRU + MLP 密度估计器"]
    STATE["同一仿真状态与参考进度"] --> CF["64种区域 mask 反事实 rollout"]
    CF --> SCORE["严格区域可行性与交互质量"]
    SCORE --> TARGET["近最优候选加权区域依赖监督"]
    TARGET --> REL["GRU + MLP 依赖预测器"]
  end
  subgraph RUN["闭环执行"]
    HIST["观测、参考与历史动作"] --> DEN["固定估计器预测密度"]
    DEN --> BASE["FiLM 条件基础策略"]
    DEN --> PRED["固定区域依赖预测器"]
    HIST --> PRED
    PRED --> MASK["优先放松低依赖区域，最多3区"]
    OBS["当前观测和 HOI 参考"] --> BASE
    OBS --> RES["区域条件残差策略"]
    DEN --> RES
    MASK --> RES
    PHASE["选项相位"] --> RES
    BASE --> ADD["基础动作 + 有界残差，裁剪"]
    RES --> ADD
    ADD --> ENV["仿真全身执行"]
    ENV --> HIST
  end
  EST --> DEN
  REL --> PRED
```

图依据原文图2与§3；64个分支发生在离线反事实监督阶段，而非每次在线控制周期。

## 核心原理

1. **密度估计。** 近期观测和参考序列、已经执行的动作组成历史；真实密度作为离线标签，GRU–MLP 回归归一化密度，MSE 训练后冻结。在线更新的是估计值而非网络权重。
2. **条件基础策略。** InterMimic teacher MLP 基座的 actor/critic 中加入 FiLM，特征变为 density-dependent scale × feature + bias。策略接收当前观测、HOI 参考与估计密度；不能从论文推断具体传感器和关节索引。
3. **区域约束。** 双手、双臂、躯干、左右腿足7区；mask 让各区保持严格或适当放松位置/旋转跟踪奖励。最多放松3区，共64种组合；每个选项持有固定 mask，附归一化选项相位。放宽约束扩大可行集合，但不保证物体任务更成功。
4. **反事实学习。** 从同一仿真起点对各 mask rollout，只检验严格区域的参考可行性，再按物体任务进展、接触几何、稳定性、早停筛选接近最优的可行候选。某区保持严格的质量加权比例形成依赖监督；策略更新后重新生成监督。
5. **残差执行。** 预测器输入交互历史和估计密度；连续依赖向量映射至 mask。固定基础策略，训练残差策略接收当前观测、参考、估计密度、mask 和相位，最终归一化动作 $a_t = \mathrm{clip}(a_t^{base}+\alpha\tanh(a_t^{res}),-1,1)$。上线只推理，不再进行反事实试验。

## 源码运行时序图

**不适用。** 未发现 DAPR 官方运行实现。原文 LaTeX 源包仅含主文、图表和排版依赖，不是训练/部署程序；上述流程图仅为论文机制图。

## 密度变化评测与基线对比

评测七种物体任务（箱包、大小箱、垃圾桶、塑料箱、桌、椅），同任务固定参考和几何，仅调整密度。训练密度为200/400/600/800，外推测试跨度50–1000（完整网格未公开）。每任务每密度每方法30条参考 ×16次随机回合＝480个 episode。

| 方法（表1） | 已见密度 SR | 未见密度 SR |
|---|---:|---:|
| InterMimic teacher | 38.47% | 37.04% |
| ResMimic（重实现） | 35.12% | 34.05% |
| MaskedMimic（重实现） | 39.43% | 38.52% |
| Domain Randomization | 50.13% | 48.44% |
| Oracle 密度条件基础策略 | 56.87% | 55.94% |
| DAPR | 64.90% | 62.81% |

- SR 指完整参考时域内不触发失败/重置；RC 指每个参考-密度条件下至少一次成功。不能把约71%的 RC 当作单次真实成功概率。
- 表2 插值 SR65.33%，外推59.57%；默认密度63.39%，训练范围内偏移65.40%。DAPR 并非所有密度都能稳定完成；Trashcan 未见 SR33.38%，LargeTable37.24%。
- 表3 已见及插值范围平均65.09%，去掉区域适配56.99%、密度适配56.86%、两者47.27%。两项模块互补，而非简单靠残差。
- 表4 GRU+FiLM 相比 MLP+拼接，Suitcase 基座 SR55.73→63.23%，LargeBox76.56→83.33%；归一化密度 MSE 分别0.10975→0.0623、0.13107→0.08925。
- 表5 四任务完整71.41%，随机区域条件66.09%，仅基础残差62.06%；表7 归因平均 Spearman0.790，但垃圾桶0.274（共同动作少）。
- 图3 的两次成功案例中，高密度负载转运和放置时较频繁放松躯干、腿足；这是定性现象，不能视作全部任务固定 mask。

## 结论

**适应负载不仅涉及控制量补偿，还涉及参考动作的哪些部分应放弃严格跟踪。**

1. 已见/未见密度下，比密度域随机化高14.77/14.37个百分点（作者同环境实验）。
2. Oracle 仅为已知密度条件基础策略，缺少区域依赖适配；DAPR 超过它并不意味着密度估计比真实密度更准确。
3. 64种反事实的开销属于离线监督生成，不能据此推断实时推理延迟或训练墙钟时间。
4. 复现实验应分开报告物体跟踪失败、身体跟踪失败、接触丢失、稳定性和完整参考成功率，避免只看动作模仿误差。
5. 论文在仿真固定几何中改变回合级密度；真实搬运还需辨识重心、摩擦和惯量，并验证状态估计与控制安全。

## 工程实践与局限

- **当前证据：** 作者报告，未独立运行；无实机对照、真实传感输入、控制周期、关节输出单位及部署脚本的核验。不能直接把归一化动作接口映射到 Unitree G1。
- **缺失补充材料：** A.1/A.2 完整证明、B.5 反事实质量定义、B.7 mask 选择及更新、C.2 完整密度网格、D.1/D.2 详细结果。已检查 PDF/HTML/LaTeX 源包及公开搜索，尚未获得；因此不猜历史长度、选项时长、阈值和动作维度，保留草稿。
- **可复现实验建议（推论）：** 先在现有 HOI 仿真固定参考、几何与初始化，比较不同密度条件下 DR、估计密度条件基础策略、区域条件残差；用相同的成对随机种子和完整参考成功定义。不把建议当作 DAPR 可运行复现。

## 关联页面

- [Loco-Manipulation](../tasks/loco-manipulation.md) — 全身接触与移动操作。
- [Residual Policy Learning](../methods/residual-policy-learning.md) — 基座加有限残差的设计。
- [InterMimic](./paper-bfm-15-intermimic.md) — DAPR 明确采用其 teacher 架构和仿真环境。
- [ResMimic](./paper-resmimic.md) — 同为残差修正参考，DAPR 更关注密度及可变区域依赖；表1采用重新实现而非直接引用原论文分数。
- [FALCON](./paper-loco-manip-161-109-falcon.md) — 外力适应全身控制，区别于从历史辨识未观测物体密度。
- [移动操作纵深路线 Stage 3](../../roadmap/depth-loco-manipulation.md) — 对照跟踪先验与残差。

## 推荐继续阅读

- [DAPR 主文 §3–4](https://arxiv.org/html/2612.32859v1)
- [InterMimic 原论文](https://arxiv.org/abs/2502.20390)
- [RMA 原论文](https://doi.org/10.15607/RSS.2021.XVII.011)

## 参考来源

- [DAPR arXiv v1 一手资料归档及缺失材料记录](../../sources/papers/dapr_arxiv_2612_32859.md)
