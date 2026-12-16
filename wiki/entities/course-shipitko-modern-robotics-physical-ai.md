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

单课设计为约 30–45 分钟，可先读图解、做预测，再运行实验；公式、细节和论文导读用于复盘。以下这张图描述的是单课学习流程，不是章节顺序。

```mermaid
flowchart LR
    A["旧方法的限制"] --> B["直觉、术语与论文"]
    B --> C["预测实验结果"]
    C --> D["在浏览器改变条件并比较"]
    D --> E["测验与复盘"]
    E --> F["带着未解决的问题读下一课"]
```

## 课程大纲：9 部分

沿[官方目录](https://modernrobotics.ru/en/#program)的第 0 至第 8 部分排列。箭头表示官网顺序，不表示每一课都是下一课的硬性先修。官网简介称 54 课，但截至 2026-12-16 英文目录列出 55 个编号课目（不含章末检查与词汇表）；下表以实际编号为准。

```mermaid
flowchart TD
    P0["0 经典机器人栈：执行器、运动学、控制、估计"]
    P1["1 从示范学习：BC、DAgger、ACT、扩散、Flow Matching"]
    P2["2 空间与规划：几何、语言、任务分解"]
    P3["3 机器人基础模型：RT、π0、GR00T 等双系统"]
    P4["4 训练数据：遥操作、人类视频、仿真"]
    P5["5 强化学习：PPO、SAC、迁移与后训练"]
    P6["6 人形机器人：步态、模仿、全身控制、移动操作"]
    P7["7 世界模型：Dreamer、JEPA、生成模型、WAM"]
    P8["8 从原型到产品：安全、可靠性、评测、实时性与成本"]
    P0 --> P1 --> P2 --> P3 --> P4 --> P5 --> P6 --> P7 --> P8
```

| 部分 | 读完应能回答 | 建议切入 |
| --- | --- | --- |
| 0 经典栈（0.1–0.4） | 规则栈如何把传感、估计、规划和控制接起来？什么问题值得交给学习？ | [0.1 规则与数据](https://modernrobotics.ru/en/lessons/0-1-dve-paradigmy.html) |
| 1 示范学习（1.1–1.8） | 为什么示范拟合不错，闭环仍可能漂离？多个可行动作和动作分块分别解决什么？ | [1.2 DAgger 与干预](https://modernrobotics.ru/en/lessons/1-2-dagger.html) |
| 2 空间表征与规划（2.1–2.3） | 如何把语言目标落到场景中的物体、空间关系和可执行子任务？ | [2.2 PerAct](https://modernrobotics.ru/en/lessons/2-2-peract.html) |
| 3 机器人基础模型（3.1–3.8） | RT 系列、开放 VLA、π0 和双系统的模型分别接收什么、输出什么？ | [3.7 Helix、GR00T 与 Gemini Robotics](https://modernrobotics.ru/en/lessons/3-7-dvukhurovnevye-arkhitektury.html) |
| 4 机器人训练数据（4.1–4.6） | 遥操作、人类视频和合成数据各能补哪种覆盖？什么时候该采失败恢复？ | [4.2 遥操作与采集](https://modernrobotics.ru/en/lessons/4-2-teleoperatsiya.html) |
| 5 强化学习（5.1–5.7） | PPO、SAC、离线强化学习和真机后训练依赖哪种交互或数据？为什么要做域随机化？ | [5.4 仿真迁移与随机化](https://modernrobotics.ru/en/lessons/5-4-perenos-iz-simulyatsii.html) |
| 6 人形机器人（6.1–6.6） | 行走、动作模仿和全身控制如何协同？边走边操作时，支撑、接触和手部目标如何分工？ | [6.4 移动操作](https://modernrobotics.ru/en/lessons/6-4-lokomanipulyatsiya.html) |
| 7 世界模型（7.1–7.5） | 预估环境变化、生成数据、辅助控制和联合生成动作分别在做什么？ | [7.4 世界动作模型](https://modernrobotics.ru/en/lessons/7-4-world-action-models.html) |
| 8 产品化（8.1–8.8） | 除了演示成功，还需验证哪些安全、可靠性、时延、基准和成本指标？ | [8.6 延迟与实时运行](https://modernrobotics.ru/en/lessons/8-6-zaderzhki-realnoe-vremya.html) |

### 按目标选课

- **想看懂 GR00T 到人形全身控制的分工：** 先读 3.7，再读 6.3、6.4 和 8.6。用同一个搬箱子案例画两条线：上层动作参考送到哪里，底层在什么时候读取反馈并更新控制。具体关节顺序和频率另查所用权重和部署配置。
- **想弄清 VLA 与 WAM 的区别：** 用 1.3、1.7 理解动作多解和分块，再对照 3.6 与 7.4。读完尝试分别写下两者的输入、训练目标，以及推理时是否必须预测未来。
- **想规划一次数据采集：** 读 1.1、1.2、4.2、4.5 和 8.4。先列出正常示范、失败恢复和留出评测三类数据，别只统计示范条数。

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
