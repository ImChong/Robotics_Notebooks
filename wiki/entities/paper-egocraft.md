---
type: entity
project_id: paper-egocraft
arxiv: "2612.29351"
project: https://egocraft-research.github.io/
code: https://github.com/AgibotTech/EgoCraft
status: complete
updated: 2026-12-20
tags: [robotics, vla, imitation-learning]
summary: "从第一视角视频提取分级动作监督、未来视觉特征与具身问答，联合预训练机器人策略。"
original: ../../sources/papers/paper-egocraft.md
sources:
  - ../../sources/papers/paper-egocraft.md
related:
  - ../methods/vla.md
  - ../methods/macrodata-egocentric-hand-action.md
  - robocasa.md
---

# EgoCraft：用第一视角人类经验预训练机器人技能 / EgoCraft: A Recipe for Turning Human Experience into Robot Skills

## 一句话定义

EgoCraft 让视角、动作标签质量和本体都不同的人类与机器人数据共享一个训练框架，不强行把每段视频变成可靠的动作示范。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| VLA | Vision–Language–Action | 视觉语言动作模型 |
| VQA | Visual Question Answering | 视觉问答监督 |
| RGB | Red Green Blue | 彩色图像输入 |

## 为什么重要

人类视频缺可靠机器人动作；把可用的动力学、语义和动作监督分开可避免错误标签污染。

## 方法与核心原理

Qwen3.5-VL-4B 编码图像和语言；约 300M 参数的联合 DiT 在条件下用流匹配联合建模 30×52 动作块与未来一秒的 DINOv3 视觉特征。机器人遥操和通过较严格动作质量门槛的人类轨迹参与动作与视觉损失；视觉专用样本用可学习占位嵌入占据状态与动作槽，动作损失不参与；静态问答通过语言头，不进入 DiT。占位嵌入是训练路由，不是部署时把有效关节观测填零。

```mermaid
flowchart TD
  A["人类第一视角视频与机器人数据"] --> B["整理多视角、语言和动作质量"]
  B --> C["可靠轨迹：动作和未来视觉监督"]
  B --> D["仅视频：视觉监督及可学习占位"]
  B --> E["静态具身问答：语言监督"]
  C --> F["Qwen 视觉语言骨干与联合 DiT"]
  D --> F
  E --> F
  F --> G["机器人后训练与闭环评估"]
```

## 评测与对比

- 作者报告预训练使用超过 10 万小时第一视角人类视频，另有人类以外的数据；不是 10 万小时机器人遥操，也不意味着每段视频有动作标签。
- 后训练评估中，RoboCasa365 为 58.56%，RoboCasa GR1 Tabletop 为 87.08%；这是两套仿真评测，不是真机成功率。真机部分另用 AgiBot G02，覆盖少样本、灵巧与长时程任务。
- 图 33 在海绵抓放与倒瓶两任务中扰动初始躯干高度或俯仰，均衡混入人类示范后的合计整任务成功率从 47.5% 到 77.5%；不是未见任意扰动的保证。

## 结论

EgoCraft 的工程重点是为不同来源提供合适监督。

- 跟踪清洗后的动作标签质量。
- 将视觉预测与动作监督分别做消融。
- 区分零样本、后训练和真实部署协议。

## 工程实践：公开源码时序

以下是[固定版本入口](https://github.com/AgibotTech/EgoCraft/blob/70dc39e8a8e05c2320e3fea0a7d82e8f571aa155/egocraft/serving/server.py)的静态核对，不是端到端运行结果。

```mermaid
sequenceDiagram
  participant A as 观测输入
  participant B as 策略与执行
  participant C as 输出
  A->>B: 客户端发送相机历史、当前状态和任务文本
  Note over B: WebSocket 解包并调用策略 predict
  Note over B: 策略反归一化并还原本体原生动作布局
  B->>C: 服务回传绝对目标动作块和推理耗时
```

## 局限

更细的人手表示在论文的灵巧手消融中反而更差。人手姿态估计误差与人机运动学差异的相对贡献未分离。公开基础权重不能自动视为真机任务后训练权重。

## 关联

- [纵深路线](../../roadmap/depth-vla.md)

- [视觉语言动作模型](../methods/vla.md)
- [第一视角手部动作数据](../methods/macrodata-egocentric-hand-action.md)
- [RoboCasa](robocasa.md)

## 参考来源与继续阅读

- [论文 v1](https://arxiv.org/abs/2612.29351v1)
- [项目页](https://egocraft-research.github.io/) · [官方代码](https://github.com/AgibotTech/EgoCraft) · [基础权重](https://huggingface.co/agibot-world/EgoCraft-4B-Base)
- [核对记录](../../sources/papers/paper-egocraft.md)
