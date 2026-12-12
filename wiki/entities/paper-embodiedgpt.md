---
type: entity
tags: [paper, llm, embodied, planning]
status: complete
updated: 2026-09-20
arxiv: "2305.15021"
related:
  - ./paper-palm-e-embodied-language-model.md
  - ./paper-saycan.md
sources:
  - ../../sources/blogs/wechat_lumina_embodied_practice_part1_llm_planner_2026-09-20.md
summary: "EmbodiedGPT（arXiv:2305.15021）：面向具身场景的 GPT 式规划模型。"
original:
  - ../../sources/papers/last500-20261212-rank-253.md
---

# EmbodiedGPT

**EmbodiedGPT**（[arXiv:2305.15021](https://arxiv.org/abs/2305.15021)）收录于 Lumina [Embodied-AI-Guide 微信专辑](../../wiki/overview/embodied-ai-guide-wechat-album-curator.md)。本页为独立详情节点；实验数字以原文为准。

## 一句话定义

**在具身数据上微调 LLM，输出可交给下游控制器的计划。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| LLM | Large Language Model | 大语言模型 |
| IL | Imitation Learning | 模仿学习 |
| BC | Behavior Cloning | 行为克隆 |

## 流程总览

```mermaid
flowchart TD
    subgraph TRN["三阶段训练"]
        T1["阶段 1：图文对话对齐预训练<br/>COCO Caption、CC3M 过滤集、LAION-400M 重标注<br/>训练 Embodied-former + 语言映射，ViT / LLaMA 冻结"] --> T2["阶段 2：复杂推理与多轮对话<br/>更新语言映射与 prefix 语言适配器"]
        T2 --> T3["阶段 3：EgoCOT 具身思维链训练<br/>Conv3D 改造为视频编码器，输入 8 关键帧<br/>微调 patch embedding、语言映射、prefix 适配器"]
    end
    subgraph INF["推理：视觉语言规划（黑色箭头）"]
        IMG["图像 / 视频输入"] --> VIT["视觉编码器 ViT"]
        VIT --> EF["Embodied-former<br/>可学习 embodied queries 与视觉 / 文本交互"]
        EF --> MAP["语言映射层（FC）<br/>得到 soft visual prompt"]
        TXT["文本提示：问题 / 任务描述 / 示例 / 对话记忆"] --> LLM
        MAP --> LLM["冻结的 LLaMA 语言模型"]
        LLM --> OUT["字幕 / 视频问答 / 具身规划"]
    end
    subgraph CTL["低层控制（红色箭头）"]
        OUT -->|"具身规划文本 x_plan"| EF2["Embodied-former 以规划为查询<br/>取出任务相关实例级特征 z_instance"]
        VIT --> EF2
        IMG --> CNN["ResNet50 + 全局平均池化<br/>得到全局特征 z_global"]
        EF2 --> POL["策略网络 g（MLP）"]
        CNN --> POL
        POL --> ACT["可执行动作（位置 / 速度等）"]
    end
    T3 -.->|"得到的模型"| INF
```

图依据：论文 §3 / Fig.2、§3.1 三阶段训练、§3.2 模型架构

## 为什么重要

表 1 衡量图像输入的生成品质，表 2 才是从计划到低层控制的闭环消融，表 3 另列用户研究评分项。

## 工程实践

文字任务理解、人工偏好和实际成功是不同证据，不能用一个评分替代。

## 局限与风险

文字任务理解、人工偏好和实际成功是不同证据，不能用一个评分替代。

## 核心信息

| 项 | 内容 |
|----|------|
| **机构** | — |
| **arXiv** | [2305.15021](https://arxiv.org/abs/2305.15021) |
| **开源** | 待核实 |

## 实验与评测

- **本页为索引级节点**（Lumina Embodied-AI-Guide 微信专辑）：正文固化定位与开源边界，**未转存原文实验表**。
- **回原文须核对的证据**：本页结论已点明「输出仍是语言/计划」——因此被评测的是**规划质量**而非动作执行精度；回原文须核对其规划评测基准，以及是否包含真机闭环而非纯离线打分。
- **读法：** 先对齐本体、任务集与成功判定，再读任何数字；勿把专辑摘要当实验结论。

## 与其他工作对比

| 维度 | 读法 |
|------|------|
| **对照工作** | 与 RT-2 的「统一高低层」路线对照：本文停在计划层、需外接技能执行器，RT-2 直接输出动作 token |
| **横比口径** | 规划层基准与动作层基准分属两类，不可混比；规划分数高不代表本体可执行。 |
| **开源状态** | **待核实** — 复现前以项目页 / 官方仓实际链接为准 |

## 结论

EmbodiedGPT 代表具身专用 LM 规划器方向。

- 输出仍是语言/计划
- 与 RT-2 统一高低层对照

## 源码运行时序图

**不适用**

## 关联页面

- [paper-palm-e-embodied-language-model](./paper-palm-e-embodied-language-model.md)
- [paper-saycan](./paper-saycan.md)
- [Agent Planning and Feedback Loops · 智能体规划与反馈执行](../methods/agent-planning-feedback.md)：EmbodiedGPT 通过三阶段对齐与 Embodied-former 在具身思维链数据上微调大语言模型，生成可执行计划交由下游低层控制器执行。
- [机器人策略学习流程 · Robot Policy Learning](../methods/robot-policy-learning.md)：EmbodiedGPT 将具身规划文本查询出的实例级视觉特征与全局特征接入策略网络输出连续控制动作，连接高层语义规划与低层策略学习。

## 参考来源

- [wechat_lumina_embodied_practice_part1_llm_planner_2026-09-20.md](../../sources/blogs/wechat_lumina_embodied_practice_part1_llm_planner_2026-09-20.md)
- [arXiv PDF](https://arxiv.org/pdf/2305.15021)：已通读方法部分（实验与附录以略读为准）：摘要、§1、§2、§3 方法（框架、模型架构、训练设置、EgoCOT / EgoVQA 数据构建）

## 推荐继续阅读

- [arXiv:2305.15021](https://arxiv.org/abs/2305.15021)


## 一手证据核对：表 1–3 与模型架构

表 1 衡量图像输入的生成品质，表 2 才是从计划到低层控制的闭环消融，表 3 另列用户研究评分项。

文字任务理解、人工偏好和实际成功是不同证据，不能用一个评分替代。

- [原文核对归档](../../sources/papers/last500-20261212-rank-253.md)。
