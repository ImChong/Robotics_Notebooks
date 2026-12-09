---
type: entity
project_id: jam-visual-robot-control
title: "JAM：视觉机器人控制的联合嵌入预测动作模型 | A Joint-Embedding Predictive Action Model for Visual Robot Control"
arxiv: "2612.10944"
project: https://mengmouxu.github.io/Jam/
code: https://github.com/Mengmouxu/JAM
venue: arXiv
tags: [paper, sjtu, world-action-model, robot-learning, manipulation]
status: complete
updated: 2026-12-09
summary: "将多台相机的同步画面压成一个场景 token，让同一因果预测器既学习示范动作造成的变化，也能根据语言和历史直接给出下一块动作。"
related:
  - ../methods/generative-world-models.md
  - ../methods/robot-policy-learning.md
original:
  - ../../sources/papers/jam.md
sources:
  - ../../sources/papers/jam.md
  - ../../sources/sites/jam.md
  - ../../sources/repos/jam.md
---

# JAM：视觉机器人控制的联合嵌入预测动作模型 | A Joint-Embedding Predictive Action Model for Visual Robot Control

## 一句话定义

将多台相机的同步画面压成一个场景 token，让同一因果预测器既学习示范动作造成的变化，也能根据语言和历史直接给出下一块动作。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
| --- | --- | --- |
| JAM | Joint-Embedding Predictive Action Model | 联合嵌入预测动作模型 |
| WAM | World Action Model | 世界动作模型 |
| OSC | Operational Space Control | 操作空间控制 |
| EMA | Exponential Moving Average | 指数滑动平均权重 |

## 核心信息

| 项目 | 说明 |
| --- | --- |
| 机构 | 上海交通大学人工智能学院（School of Artificial Intelligence, Shanghai Jiao Tong University） |
| 版本 | arXiv:2612.10944v1，2026-12-04 |

## 为什么重要

无需先生成未来视频或反复搜索视觉目标，减少了控制查询的计算量。代价是单个场景 token 可能丢失夹爪接触附近的细节。

## 核心机制

- DINOv3 提取视觉信息，多视角聚合后保留短历史；用 SigLIP 编码语言。
- 示范动作条件用于预测后续潜状态变化，语言条件用于预测动作块及对应变化。动作监督、表征正则和有符号视觉变化对齐共同训练，像素解码不是控制的必经步骤。
- 闭环时新 RGB 更新历史；LIBERO 输出 8×7 原生 OSC 指令，RoboTwin Base 输出 24×16 双臂位姿与夹爪目标，后者用上一条命令作为参考，而非把实测关节状态输入模型。

## 流程总览

```mermaid
flowchart LR
    A["同步多视角 RGB"] --> B["场景 token 历史"]
    B --> C["共享因果预测器"]
    D["示范动作或语言指令"] --> C
    C --> E["训练：潜状态变化"]
    C --> F["执行：原生动作块"]
    F --> G["仿真执行与新观测"]
    G --> A
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant M as eval.libero.eval_manager
    participant R as RoboScope runner
    participant P as JAMPolicyService
    participant J as jam.inference
    participant E as LIBERO 环境
    M->>R: 分发官方初态和评测配置
    R->>P: 通过适配器加载 EMA 检查点
    P->>J: 使用 close_loop 辅助入口加载策略
    R->>E: 重置和预热环境
    loop 回合未结束
        E-->>R: 双路 RGB 与执行步数
        R->>P: act 接收观测
        P->>J: 更新历史并在重规划边界生成 OSC 动作块
        P-->>R: 返回到下一采集点的动作子块
        R->>E: 执行动作并记录结果
    end
    R-->>M: 汇总回合结果
```

## 工程实践

[官方实现](../../sources/repos/jam.md)发布了训练、推理、评测与检查点。先用官方权重和单个固定初态复现，再扩展套件；训练依赖另行获取 DINOv3 骨干及示范。RoboTwin 与 LIBERO 的动作转换路径不同。本次未运行仿真、GPU 或真机。

## 评测

- **LIBERO（表 1）：** 0.09B 模型在 2,000 回合四套件平均 98.4%，其中 Long 95.0%。25.7 ms 是 A100 上准备好 GPU 输入到动作块的单查询均值，含视觉编码，不含相机到电机。
- **RoboTwin 2.0（表 2）：** 0.37B Base 的 Clean / Random 为 85.44% / 83.84%，平均 84.64%；同表 Fast-WAM 91.83%，不能称全面领先。
- **消融（表 3）：** 同预算、同协议下，纯动作模仿 88.0%，去掉运动对齐为 94.2%，冻结视觉编码器为 93.9%。

## 局限与风险

腕相机位移会带来与操作无关的背景变化；成功示范也难覆盖失手恢复。紧凑表征可能遗漏精细接触误差；论文不提供真机成绩。 参见[方法背景](../methods/generative-world-models.md)和[工程对照](../methods/robot-policy-learning.md)。

## 对比与选型

相比单独学习动作模仿，论文的同预算消融显示加入状态转移目标有收益。但 RoboTwin 同表 Fast-WAM 仍更高，选型应按具体任务与端到端延迟，而不是按单次前向速度排名。

## 结论

- 分开测查询、控制周期和整回合时延。
- 用相同视觉输入、初态和动作单位比较策略。
- 接触密集任务另外测偏移和恢复，不只看平均成功率。

## 关联页面

- [方法背景](../methods/generative-world-models.md)
- [工程对照](../methods/robot-policy-learning.md)
- [纵深路线](../../roadmap/depth-wam.md)

## 参考来源

- [论文原文归档](../../sources/papers/jam.md)
- [项目页核对](../../sources/sites/jam.md)
- [官方源码归档](../../sources/repos/jam.md)

## 推荐继续阅读

- [作者项目页与演示](https://mengmouxu.github.io/Jam/)
