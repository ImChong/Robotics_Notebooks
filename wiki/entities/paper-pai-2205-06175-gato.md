---
type: entity
tags: [curated-index, physical-ai, awesome-physical-ai, paper, paper]
status: complete
updated: 2026-12-12
arxiv: "2205.06175"
summary: "将文本、图像、状态和动作变成统一序列，离线用自回归模型学习控制；部署输入相同 token 接口，动作 token 解码成对应控制量。跨任务共享权重并不表示输出动作物理单位统一。"
related:
  - ../methods/vla.md
  - ../methods/embodied-agent-benchmarking.md
  - ../overview/awesome-physical-ai-technology-map.md
  - ../tasks/manipulation.md
sources:
  - ../../sources/papers/primary_pai_2205_06175.md
  - ../../sources/papers/pai_awesome_2205_06175_gato.md
  - ../../sources/repos/awesome-physical-ai-union-catalog.md
  - ../../sources/repos/awesome-physical-ai-natnew.md
  - ../../sources/repos/awesome-physical-ai-aichr.md
original:
  - ../../sources/papers/primary_pai_2205_06175.md
---

# Gato · Gato：跨任务共享参数与 token 接口的通用智能体

## 一句话定义

将文本、图像、状态和动作变成统一序列，离线用自回归模型学习控制；部署输入相同 token 接口，动作 token 解码成对应控制量。跨任务共享权重并不表示输出动作物理单位统一。

## 英文缩写速查

| 缩写或术语 | 含义 |
|---|---|
| BC | Behavior Cloning，行为克隆 |
| CNN | Convolutional Neural Network，卷积神经网络 |

## 为什么重要

同一个序列模型可以共享语言、视觉和控制的表示；评价时仍需保留任务各自的输出语义。

## 流程总览

```mermaid
flowchart TD
    A["多模态数据<br/>文本 / 图像 / 离散值 / 连续值"] --> B["Tokenization<br/>文本 SentencePiece，图像 16×16 patch，<br/>连续值 mu-law + 1024 bin"]
    B --> C["按规范顺序拼成扁平 token 序列<br/>观测 token + 分隔符 + 动作 token"]
    C --> D["Embedding<br/>查表嵌入 / ResNet block 嵌入图像 patch<br/>+ 位置编码"]
    D --> E["1.2B decoder-only Transformer<br/>自回归预测下一个 token"]
    E --> F["损失 mask<br/>仅文本与动作 token 计入 loss"]
    P["提示条件 Prompt<br/>训练时 25% 序列前置同任务示范"] -.-> C
    E --> G["部署：逐 token 采样动作向量"]
    G --> H["反向 tokenization 解码动作<br/>发送给环境"]
    H --> I["环境返回新观测"]
    I --> C
```

图依据：§2–5、表 1–3、机器人微调及附录。这是论文方法图，不是源码运行时序图。

## 评测与指标

论文称 604 项评估任务中超过 450 项达到专家得分的一半，这不是二值成功率或 604 项实体机器人操作。真实 Sawyer 堆叠分别见 Skill Generalization 和 Skill Mastery 表。

## 工程实践

记录每种任务的动作离散化、历史窗口、闭环频率、专家归一化分母；将人机视觉语言任务和控制任务的分数分开。

## 局限与复现状态

没有核实能复现论文多域训练的同版本完整权重及私有数据；尤其不能把模拟 Robotics 操作分数冒作真实结果。

## 与其他工作对比

Gato 用统一自回归序列覆盖多任务、模态和平台；专用策略通常只覆盖一个窄域。

## 结论

统一 token 接口不是动作单位、坐标和硬件安全的自动对齐。

## 关联页面

- [VLA（Vision-Language-Action）](../methods/vla.md)
- [Embodied Agent Benchmarking · 具身智能体评测方法](../methods/embodied-agent-benchmarking.md)
- [Awesome Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md)
- [Manipulation](../tasks/manipulation.md)

## 参考来源

- [固定版本原文（PDF）](https://arxiv.org/pdf/2205.06175v3)
- [原文核对记录](../../sources/papers/primary_pai_2205_06175.md)
- [pai_awesome_2205_06175_gato.md](../../sources/papers/pai_awesome_2205_06175_gato.md)
- [awesome-physical-ai-union-catalog.md](../../sources/repos/awesome-physical-ai-union-catalog.md)
- [awesome-physical-ai-natnew.md](../../sources/repos/awesome-physical-ai-natnew.md)
- [awesome-physical-ai-aichr.md](../../sources/repos/awesome-physical-ai-aichr.md)

## 推荐继续阅读

- [原文摘要及版本记录](https://arxiv.org/abs/2205.06175v3)
- [VLA（Vision-Language-Action）](../methods/vla.md)
- [Embodied Agent Benchmarking · 具身智能体评测方法](../methods/embodied-agent-benchmarking.md)
