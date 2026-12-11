---
type: entity
tags: [paper, humanoid-paper-notebooks, paper-notebook-stub]
status: complete
updated: 2026-12-10
arxiv: "2508.04931"
summary: "INTENTION 想让机器人不再依赖精确物理模型 + 预编排动作序列，而是像人一样凭直觉与环境交互：用 Grounded VLM 做场景推理，用 Memory Graph（记忆图） 把过去任务交互沉淀成\"经验\"，再用 Intuitive Perceptor（直觉感知器） 从图像里抽取物理关系与可供性（affordance），三者合起来在新场景也能推断出合适的交互行为，而不需要反复给指令。"
original: ../../sources/papers/humanoid_pnb_intention.md
sources:
  - ../../sources/papers/humanoid_pnb_intention.md
related:
  - ../overview/paper-notebook-category-08-navigation.md
  - ../overview/humanoid-paper-notebooks-index.md
---

# INTENTION

**INTENTION: Inferring Tendencies of Humanoid Robot Motion Through Interactive Intuition and Grounded VLM** 收录于 [Robot Learning Paper Notebooks](https://imchong.github.io/Robot_Learning_Paper_Notebooks/index.html)（分类：08_Navigation），深读笔记已完成。本页是 **笔记摘要**：要点编译自深读笔记，细节以笔记原文与论文 PDF 为准。

## 一句话定义

INTENTION 想让机器人不再依赖精确物理模型 + 预编排动作序列，而是像人一样凭直觉与环境交互：用 Grounded VLM 做场景推理，用 Memory Graph（记忆图） 把过去任务交互沉淀成"经验"，再用 Intuitive Perceptor（直觉感知器） 从图像里抽取物理关系与可供性（affordance），三者合起来在新场景也能推断出合适的交互行为，而不需要反复给指令。

## 英文缩写速查

| 缩写 | 全称 | 解释 |
|---|---|---|
| VLM | Vision-Language Model | 视觉 - 语言基础模型 |
| Grounded VLM | —— | 把 VLM 的语义输出**对齐 / 落地**到具体物体、空间与可执行行为 |
| Affordance | —— | 可供性：物体"能被怎么用"的属性（可抓、可推、可拉…） |
| Memory Graph | —— | 记忆图：以图结构存储历史交互场景与决策 |

## 为什么重要

- **直觉式交互范式**：把"人凭直觉动手"建模成 VLM + 记忆 + 可供性的组合，是模型驱动控制之外的一条思路
- **记忆驱动决策**：Memory Graph 把"经验"显式化，为长程、多任务的人形自主操作提供可累积的知识载体
- **VLM 落地**：展示了 Grounded VLM 如何从"会描述"走到"会动手"，对具身 VLA / 导航操作类工作有借鉴价值

## 流程总览

```mermaid
flowchart TD
    subgraph 学习阶段["学习阶段：构建 MemoGraph"]
        A["场景状态 S_n<br/>人类指令 I_n + 原始传感输入"] --> B["Intuitive Perceptor P<br/>RGB + VLM + function calling<br/>提取物体状态 T_n"]
        B --> C["VLM 规划器 Vp<br/>在技能库 Π 中选动作 a_n"]
        C --> D["执行 a_n"]
        D --> E["任务成功评估 C_n"]
        E --> F["编码为任务图 g_n<br/>S_n, T_n, a_n, C_n"]
        F --> G[("MemoGraph M")]
    end
    subgraph 推理阶段["推理阶段：新场景"]
        H["观察当前场景 S_t<br/>Perceptor 提取 T_t，构建场景图 G_t"] --> I["检索 M 中全部任务图"]
        G --> I
        I --> J["图匹配打分<br/>S_W = α·S_N + β·S_L + γ·S_I"]
        J --> K["语言模型评估器<br/>评估匹配合理性并筛选动作"]
        K --> L["生成控制代码<br/>从 Motion Library 执行 a_t"]
        L --> M["更新状态 C_t"]
        M -->|未完成| H
    end
```

图依据：论文 §III-A / Algorithm 1、§III-B / Fig.2、§III-D / Eq.(4)

## 核心机制

1. **提出 INTENTION 框架**：用「交互直觉」替代「精确模型 + 预定义序列」，让人形机器人在新场景里自主推断交互行为。
2. **Memory Graph**：以图结构沉淀历史交互经验，提供"类人"的任务记忆与决策类比能力。
3. **Intuitive Perceptor**：显式从视觉场景抽取物理关系与可供性，把人类的物理直觉接口化。
4. **Grounded VLM 落地**：把 VLM 的语义推理对齐到具体物体与可执行行为，打通"看懂场景 → 动手"的链路。
5. **去指令依赖**：核心卖点是**无需重复指令**即可泛化到未见场景，降低对人工编排的依赖。

方法拆解（深读笔记小节）：Grounded VLM —— 场景语义推理底座；Intuitive Perceptor（直觉感知器）—— 从图像抽物理关系与可供性；Memory Graph（记忆图）—— 把历史交互沉淀成经验；三者协同。

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 解决什么问题

传统操作控制 / 规划路线高度依赖两样东西：

1. **精确的物理模型**——一旦实际物体的质量、摩擦、形状与模型有出入，控制就容易失败； 2. **预定义的动作序列**——在结构化环境里有效，但**换个新任务 / 新物体就难以泛化**。

## 核心信息

| 字段 | 内容 |
|------|------|
| 分类 | 08_Navigation |
| 深读笔记 | <https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/08_Navigation/INTENTION__Inferring_Tendencies_of_Humanoid_Robot_Motion_Through_Interactive_Int/INTENTION__Inferring_Tendencies_of_Humanoid_Robot_Motion_Through_Interactive_Int.html> |
| arXiv | <https://arxiv.org/abs/2508.04931> |
| 发表 | 2025-08-06 (arXiv) |
| 源码 | 截至当前未见公开发布（论文未给出 GitHub / 项目页链接） |
| 笔记阅读日期 | 2026-06-24 |

## 实验与评测

- 本页是深读笔记的摘要，没有搬运原文的量化结果；量化 benchmark、消融与实机指标以 **深读笔记与论文 PDF** 为准（链接见 [参考来源](#参考来源)）。

## 结论

**INTENTION 的赌注是「用直觉替代模型」：把精确物理模型加预定义动作序列，换成 VLM 语义推理 + 记忆图经验 + 可供性感知，泛化性来自经验类比而不是建模精度。**

- 三个部件分工明确：Grounded VLM 把语义输出对齐到具体物体与可执行行为，Intuitive Perceptor 从图像抽物理关系与可供性，Memory Graph 把历史交互沉淀成可复用经验。
- 真正的卖点指标是 **去指令依赖**：在未见场景无需反复给指令即可推断合适的交互行为，这也是判断该框架成不成立的关键。
- 适用边界与风险：它绕开的正是精确物理模型，因此对质量/摩擦/形状敏感的精细力控并非其主场；决策质量还取决于记忆图里已经积累了什么。
- 工程落地：截至笔记撰写时 **未见公开源码或项目页**，复现门槛应按此预期，不要假设可直接跑通。
- 本页为深读笔记的笔记摘要，量化 benchmark 与消融以笔记和论文 PDF 为准。

## 与其他工作对比

- 与 [paper-notebook-category-08-navigation](../overview/paper-notebook-category-08-navigation.md)、[humanoid-paper-notebooks-index](../overview/humanoid-paper-notebooks-index.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 局限

- **主要边界：** 方法在极端未见分布、算力/传感硬件约束及跨本体迁移场景下仍存在性能退化风险，实际部署前需进行充分验证。

## 关联页面

- 分类父节点：[paper-notebook-category-08-navigation](../overview/paper-notebook-category-08-navigation.md)
- 总索引：[humanoid-paper-notebooks-index.md](../overview/humanoid-paper-notebooks-index.md)

## 关联页面

- [视觉表征学习](../methods/visual-representation-learning.md)：对照图像特征与下游视觉任务。
- [机器人视觉感知](../methods/robot-visual-perception.md)：了解视觉观测与机器人接口。

## 参考来源

- [humanoid_pnb_intention.md](../../sources/papers/humanoid_pnb_intention.md)
- 深读笔记：<https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/08_Navigation/INTENTION__Inferring_Tendencies_of_Humanoid_Robot_Motion_Through_Interactive_Int/INTENTION__Inferring_Tendencies_of_Humanoid_Robot_Motion_Through_Interactive_Int.html>
- 论文：<https://arxiv.org/abs/2508.04931>
- [arXiv PDF](https://arxiv.org/pdf/2508.04931)：已通读方法部分（实验与附录以略读为准）：§III Methodology（A 问题定义与 Algorithm 1、B 框架、C Intuitive Perceptor、D 图构建与匹配）、§IV-A 实验设置

## 推荐继续阅读

- [机器人论文阅读笔记：INTENTION](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/08_Navigation/INTENTION__Inferring_Tendencies_of_Humanoid_Robot_Motion_Through_Interactive_Int/INTENTION__Inferring_Tendencies_of_Humanoid_Robot_Motion_Through_Interactive_Int.html)
