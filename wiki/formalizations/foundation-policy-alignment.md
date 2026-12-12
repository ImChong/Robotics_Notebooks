---
type: formalization
tags: [foundation-policy, machine-learning, math, alignment, multi-task]
status: complete
updated: 2026-12-12
related:
  - ../methods/vla.md
  - ../concepts/embodied-scaling-laws.md
  - ./vla-tokenization.md
original: ../../sources/papers/rt2-rtx-cpc-policy-alignment-primary.md
sources:
  - ../../sources/papers/rt2-rtx-cpc-policy-alignment-primary.md
  - ../../sources/papers/rl_foundation_models.md
summary: "在多来源机器人数据上分别对齐观测、任务和动作接口，使用带本体契约的动作预测；对比学习与动作模仿是不同目标，共享表示不等于跨本体可执行。"
---

# Foundation Policy Alignment（基础策略的观测、任务与动作对齐）

## 一句话定义

多来源机器人数据可以共用表示和训练目标，但同一动作在不同本体上的坐标、单位、控制周期与幅值边界仍需显式定义。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
| --- | --- | --- |
| VLA | Vision-Language-Action | 从视觉、语言观测到动作的模型 |
| CPC | Contrastive Predictive Coding | 从上下文辨别正样本，学习可预测表示 |
| RLDS | Reinforcement Learning Datasets | 记录嵌套回合与步级数据的格式 |
| DoF | Degrees of Freedom | 独立运动自由度 |

## 为什么重要

记录结构一致、语义相近、动作能执行是三种不同程度的对齐。共享嵌入或固定维度允许共训，但并不能把某机器人的命令原样传给另一机器人。

## 核心原理

### 动作似然与数据契约

设 $o$ 为观测，$l$ 为指令，$i$ 为本体或数据配置索引，$\mathbf a$ 为对应本体内采集的动作。一个用于说明接口的交叉熵是

$$
\ell_{\mathrm{act}}=-\sum_{t=1}^{h}\log p_\theta(a_t\mid o,l,i,a_{<t}).
$$

这里的 $i$ 不要求每个论文都显式输入机型 token；它也可以只出现在数据适配与部署配置中。$h$ 是此处自回归动作 token 数，不是物理控制步数。

- **RT-2 §3：** 将末端相对位置、转动和夹爪的连续量编码为离散量，加入终止位形成八个整数；共同微调机器人和网页任务数据。机器人动作提示下限制可采样 token，而网页视觉问答仍允许语言输出。这证明特定接口上可利用网页语义，不表示模型能为任意机器人生成可执行动作。
- **Open X-Embodiment §II–III：** RT-X 选固定相机视角与统一七维末端动作结构，但论文明确不统一所有数据集的末端参考系，并允许绝对或相对位置和速度。因此，七维结构是共训约定，不是世界坐标下同一个动作。其五种小数据域中 RT-1-X 比各自原有法高的域有四种，结果不是所有任务都提升。

### 对比学习是可选的表示目标

CPC 中的 InfoNCE 用上下文预测哪个候选是正样本。作为一般形式，令 $z$ 为上下文表示，正样本为 $a_+$，集合 $\mathcal{C}$ **包括正样本及负样本**，评分为 $s(z,a)$，温度为 $\tau>0$：

$$
\ell_{\mathrm{NCE}}=-\log\frac{\exp(s(z,a_+)/\tau)}{\sum_{a\in\mathcal{C}}\exp(s(z,a)/\tau)}.
$$

把候选设成动作只是可用的建模选择，不是 CPC 论文的机器人实验，也不是 RT-2 或 RT-X 的训练损失。对比优化改善表示一致性，仍需独立检查动作预测与控制。

```mermaid
flowchart LR
  A["异构观测、指令和示范"] --> B["记录机型、时间、坐标系与动作单位"]
  B --> D["按选定接口编码动作"]
  D --> E["共享模型与动作预测目标"]
  E --> F["按目标本体解码、限幅和验证"]
  B -.可选表示学习.-> C["正负候选的对比监督"]
```

## 工程实践

给每个数据源记下坐标系、相对还是绝对、单位、夹爪与终止码、控制周期和量程。用数值回环检查编码／解码，再做同机体与跨机体的留出实验；相同动作长度不是接口兼容的证据。

## 局限

统一词表不自动修复时钟、视觉位置或接触能力差异。原文所用数据和评测不覆盖各种形态，不把语言或视觉转移等同于真机任务成功。公式与图为形式化对照，不是独立软件运行时序，未执行训练或机器人测试。

## 关联页面

- [视觉—语言—动作模型](../methods/vla.md)
- [动作分词](./vla-tokenization.md)
- [具身规模法则](../concepts/embodied-scaling-laws.md)

## 参考来源

- [RT-2、RT-X 与 CPC 一手资料核对](../../sources/papers/rt2-rtx-cpc-policy-alignment-primary.md)

## 推荐继续阅读

- [RT-2](https://arxiv.org/abs/2307.15818)
- [Open X-Embodiment](https://arxiv.org/abs/2310.08864)
