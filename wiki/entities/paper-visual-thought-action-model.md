---
type: entity
project_id: visual-thought-action-model
tags: [paper, robotics]
status: complete
updated: 2026-12-18
arxiv: "2612.19032"
summary: "让视频专家规划较长的视觉事件，再把视觉计划压成高频控制可复用的动作记忆。"
project: https://visual-thought-action-model.github.io/
sources:
  - ../../sources/papers/visual-thought-action-model-arxiv-2612-19032.md
  - ../../sources/sites/visual-thought-action-model.md
original:
  - ../../sources/papers/visual-thought-action-model-arxiv-2612-19032.md
related:
  - ../concepts/world-action-models.md
  - ../methods/agentic-manipulation-policies.md
  - ../tasks/manipulation.md
---

# VTA：用视觉想象指导闭环操作 | Visual Thought Action Model: Grounding Video Foundation Models for Generalizable Robot Manipulation

## 一句话定义

让视频专家规划较长的视觉事件，再把视觉计划压成高频控制可复用的动作记忆。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| IDM | Inverse Dynamics Model | 将视觉计划编译为动作表征 |

## 为什么重要

仅靠回放视觉想象无法应对新观测；仅用高频动作策略则不具备同样的长时序视频先验。

## 核心原理

规划器结合当前观测和历史选择子任务及视频长度。MiniMax H3 在事件边界生成整段视觉计划；逆动力学模型（IDM）读取视频生成的注意力 K/V，编译成逐层、只读的计划记忆，随后可释放稠密视频缓存。IDM 解出的动作行数用来确定该事件的执行预算，不作为真机直接回放。VLA 用当前头部视角、腕部相机、本体状态、因果历史及计划记忆预测动作块，只执行前缀，再用新观测重算。

```mermaid
flowchart LR
  A["任务、当前观测、历史"] --> B["划分下一个完整语义事件"]
  B --> C["视频专家生成事件计划"]
  C --> D["IDM 压缩视频 K/V 为只读动作记忆"]
  D --> E["VLA 结合新观测预测动作块"]
  E --> F["执行前缀并更新观测"]
  F -->|事件内| E
  F -->|预算用完且任务未完成| B
```

## 评测与证据

| 口径 | v1 作者报告 | 不能外推为 |
| --- | --- | --- |
| RoboDojo-Open | 视频指令跟随 88.13%；监督适配后的执行成功率 7.00%，冻结视频专家与 IDM 后用 RL 精炼 VLA，执行成功率 31.50% | 视频看起来对不等于动作做成；约 20 小时是目标本体视频专家适配数据，不是整个系统总训练数据 |
| RoboTwin 2.0 | 清洁场景训练，50 项任务的 Clean-to-Random 成功率 83.80%，Clean 为 86.36% | 不是物理机器人成功率 |
| 五项未见真机任务 | VTA 81/100，Astra 直接控制 21/25；平均任务完成时间约 25 秒对 15 分钟 | 两者各任务试验次数不同；约 36 倍是该协议的任务耗时比较，不是单次推理加速 |

## 与其他工作对比

- [Cosmos-Latent-Policy](./paper-cosmos-latent-policy.md) 把视频生成器留在训练期；VTA 部署时仍在语义事件边界生成视频计划，但不会每次反馈都重生成。
- 正文表 VI：相较稠密视频 K/V，事件记忆把缓存从 10.510 GB 降到 0.118 GB、动作专家前向从 105.0 ms 降到 27.0 ms。稠密缓存用合成张量测量，且前向时间不含图像编码。含编码的事件内反馈为 **15 Hz**，不含边界的约 **6 秒视频生成**和 **200 ms 编译**，也不是电机更新频率。

## 工程实践

留下计划视频、动作执行时间和末端偏差，回查失败到底是规划偏了还是跟踪没做成。

按[智能体操作策略](../methods/agentic-manipulation-policies.md)将事件决策与执行分开，结合[操作任务定义](../tasks/manipulation.md)独立验收动作结果。记录事件边界的等待时间和事件内反馈周期，不要用 27 ms 前向估算任务节拍。

## 局限与风险

作者在倒水例中观察到视频遵循指令却完成不了动作，RL 也没有解决该例。2026-12-18 核对作者主页及外链：未见可验证的 VTA 官方 GitHub、权重或训练数据入口；没有源码运行时序可核对，流程图依据论文。

## 结论

视频计划是闭环策略的输入，不是闭环控制本身。

## 关联页面

- [WAM 纵深路线：先计划未来再解码动作](../../roadmap/depth-wam.md)
- [世界动作模型](../concepts/world-action-models.md)
- [智能体操作策略](../methods/agentic-manipulation-policies.md)
- [机器人操作](../tasks/manipulation.md)

## 参考来源

- [一手资料归档](../../sources/papers/visual-thought-action-model-arxiv-2612-19032.md)
- [作者主页与开放状态](../../sources/sites/visual-thought-action-model.md)

## 推荐继续阅读

- [论文正文](https://arxiv.org/html/2612.19032v1)
- [作者项目页](https://visual-thought-action-model.github.io/)
