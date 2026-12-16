---
type: entity
project_id: shipitko-modern-robotics-physical-ai
project: https://modernrobotics.ru/en/
code: https://github.com/oleg-Shipitko/modern-robotics
repository_owner: oleg-Shipitko
tags: [course, robot-learning, physical-ai]
status: complete
updated: 2026-12-16
summary: "Oleg Shipitko 的免费双语课程，以浏览器实验串起经典控制、模仿学习、VLA、人形机器人及世界模型。"
original:
  - ../../sources/courses/shipitko-modern-robotics-physical-ai.md
sources:
  - ../../sources/courses/shipitko-modern-robotics-physical-ai.md
related:
  - ../methods/imitation-learning.md
  - ../methods/vla.md
  - ./modern-robotics-book.md
---

# 现代机器人与物理 AI 交互课程 | Modern Robotics and Physical AI

## 一句话定义

Oleg Shipitko 开设的免费课程，以论文导读和浏览器小实验讲解机器人从经典控制走到学习策略，再讨论怎么部署。它不是 Lynch 和 Park 的同名教材。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
| --- | --- | --- |
| BC | Behavior Cloning | 用示范动作监督学习策略 |
| VLA | Vision-Language-Action | 用视觉、语言等观测决定机器人动作 |
| RL | Reinforcement Learning | 通过交互反馈学习策略 |

## 为什么重要

教程把“为什么上一个方法不够用”作为起点。比如第 0.1 课让规则、端到端和混合方案面对同一类小场景，再改示范量和光照覆盖，看到训练曲线和新场景表现为什么不一定同步。

## 核心原理

官方大纲为 9 部分、54 课：经典栈、从示范学习、空间表征与规划、机器人基础模型、数据、强化学习、人形机器人、世界模型、从原型到产品。章节检查和词汇表另设。单课设计为约 30–45 分钟，可先读图解、做预测，再运行实验；公式、细节和论文导读用于复盘。

```mermaid
flowchart LR
    A["旧方法的限制"] --> B["直觉、术语与论文"]
    B --> C["预测实验结果"]
    C --> D["在浏览器改变条件并比较"]
    D --> E["测验与复盘"]
    E --> F["带着未解决的问题读下一课"]
```

## 工程实践

有控制背景时，可先从[模仿学习](../methods/imitation-learning.md)部分的 BC 和 DAgger 入手，再接[机器人 VLA](../methods/vla.md)和世界模型。先问“下一步动作的数据从哪里来”，再追问“它的预测能否用闭环结果验证”。学完第 0.1 课后，可另用真实平台数据检查延迟、噪声和失效恢复，不把课内成功率当真机指标。

### 源码运行时序图

第 0.1 课的手动训练按钮路径。构建器把 `sim.js` 与 UI 模块内嵌到课页；下图只画浏览器阶段。

```mermaid
sequenceDiagram
    participant U as 学习者
    participant P as ui-lab2
    participant R as sim.js
    U->>P: 设示范数量和光照选项并点击训练
    P->>R: 分批推进 trainModelsGen
    R-->>P: 数据、训练进度和模型
    P->>R: 在测试场景运行端到端与混合策略
    R-->>P: 各场景结果
    P-->>U: 更新损失、结果和规模对比图
```

## 局限

实验是小模型和教学模拟，不需要真机，也不证明现代大模型的真实部署效果。免注册，学习进度保存在当前浏览器。课程文字与插图的授权区别于实验代码；本次核对课程大纲和代表源码，未逐课运行。

## 关联页面

- [Modern Robotics 教材](./modern-robotics-book.md)：Lynch 与 Park 的教材更适合系统学习刚体运动、运动学和动力学。
- [行为克隆与模仿学习](../methods/imitation-learning.md)：理解演示覆盖与分布偏移。

## 参考来源

- [官方英文课程](https://modernrobotics.ru/en/) · [大纲、首课及源码归档](../../sources/courses/shipitko-modern-robotics-physical-ai.md)。

## 推荐继续阅读

从第 0.1 课比较规则和学习方法，再做 BC 与 DAgger 实验，观察采集更多相似示范和补采恢复动作的差别。
