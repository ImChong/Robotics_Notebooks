---
type: entity
project_id: paper-sagevla-d0
arxiv: "2612.02556"
project: https://sage-physicalai.github.io/SageVLA-D0/
code: https://github.com/Sage-PhysicalAI/SageVLA-D0
tags: [paper, vla, dexterous-manipulation, force-control]
status: complete
updated: 2026-12-18
summary: "SageVLA-D0 以 10 Hz 规划协调臂手动作，复用语义与带时序的机械臂参考，由 40 Hz 反应策略用腕部力和位姿修正机械臂。"
original: ../../sources/papers/sagevla-d0-arxiv-2612-02556.md
sources:
  - ../../sources/papers/sagevla-d0-arxiv-2612-02556.md
related:
  - ../methods/vla.md
  - ../methods/direct-force-feedback-control.md
  - ../tasks/manipulation.md
  - ./paper-sagevla-a2.md
---

# SageVLA-D0：慢速臂手规划与快速力反馈纠偏 | A Dual-System Framework for High-Frequency Interaction-Aware Dexterous Manipulation

## 一句话定义

System 1 负责决定手和臂接下来怎样配合；System 0 不重新看一遍画面，而是结合上一轮计划和最新的腕力、末端位姿，当场修正机械臂轨迹。

## 英文缩写速查

| 缩写 | 英文全称 | 本文含义 |
| --- | --- | --- |
| VLA | Vision-Language-Action | 用视觉、语言及机器人状态规划动作 |
| K/V | Key / Value | 下层复用的视觉语言注意力缓存 |
| F/T | Force / Torque | 腕部测得的三轴力和三轴力矩 |

## 为什么重要

插入或擦拭时，接触变化比视频语言规划快。如果每次感到阻力都等上层重新推理，纠偏就晚了。D0 把语义判断与接触修正放在不同的更新节拍，手仍按上层的计划执行。

## 核心机制

```mermaid
flowchart LR
    A["相机、任务和本体状态"] --> B["System 1：10 Hz 臂手规划"]
    B --> C["缓存视觉语言上下文、按时间索引的臂参考和观测时戳"]
    B --> D["手沿上层计划执行"]
    C --> E["System 0：40 Hz 修正机械臂动作块"]
    F["最新末端位姿与腕部力矩历史"] --> E
    E --> G["替换还未执行的机械臂动作"]
    G --> F
```

- **数据与训练**：System 1 用人和机器人操作数据及视觉语言数据预训练，使用统一的 98 维状态/动作布局。System 0 在冻结 System 1 后用成对的位姿与腕部力数据训练，再做任务后训练，学习按语义和计划阶段纠偏。
- **异步节拍**：报告 §3.2 中每个 100 ms 规划周期里，System 0 沿用上个有效缓存并每 25 ms 读新反馈。观测年龄输入用于判断同一段参考执行到了哪里，10/40 Hz 是规划/修正速率，不是电机环频率。
- **修什么**：两层都描述机械臂运动，但只有快速层的臂轨迹参与局部替换；System 0 的预测腕力用于辅助学习，而非直接当作下发的关节力矩。

## 实验与评测

| 对照 | v2 作者报告 |
| --- | --- |
| 六个真机任务、七个设置 | 同一上层策略从 45.71% 提至 85.71% 平均成功率 |
| 频率消融 | 四项组的平均成功率 40 Hz 为 87.50%，60 Hz 为 74.17%；更快不总是更好 |
| 十字拔取，均用力反馈 | 有位置—力预训练为 80%，无该预训练为 60%；峰值力分别 27.93 N 与 37.55 N |
| 仿真 | 发布的 System 1 在 DexJoCo 随机物体和 DexVerse 评估分别为 66.18% 与 53.79%；不等于双系统真机结果 |

## 与其他工作对比

对照 [SageVLA-A2](./paper-sagevla-a2.md) 时，D0 的独立变化是为接触阶段显式引入力反馈和按时序索引的臂参考，而不是仅换一个上层策略。与[直接力反馈控制](../methods/direct-force-feedback-control.md)相比，这里学习的是上下文条件下的臂轨迹修正，不直接等同于经典力环。Dhow 研发手记里的 System 2 是设想，并非 D0 评测中的第三层。

## 结论

当接触先于下一次视觉决策变化，让快速层拿着上次计划纠偏，比单纯提高上层推理频率更有针对性。

- 真机验收先区分规划更新、修正更新和底层执行频率。
- 保留参考时间戳和观测年龄，避免缓存还在但相位错了。
- 不把发布的 System 1 权重当作论文评测中的完整双系统。

## 工程实践

先用 [VLA](../methods/vla.md) 的观测/动作契约核对指令、相机和每个本体的归一化，再按[操作任务](../tasks/manipulation.md)检查不同接触阶段。官方 README 的 Base、DexJoCo、DexVerse 三项公开权重均是 System 1；真实双系统运行还需另有 System 0 或联合检查点、相机/坐标系配置与硬件适配。源码 CC BY-NC-SA 4.0，不是可直接忽略非商业和相同方式共享条款的许可证。

### 源码运行时序

仅静态核对固定快照的 [client.py](https://github.com/Sage-PhysicalAI/SageVLA-D0/blob/eab826a7a12ef4a39e8e7b6ca5d6e3b287883a7b/deployment/client.py) 与 [serve.py](https://github.com/Sage-PhysicalAI/SageVLA-D0/blob/eab826a7a12ef4a39e8e7b6ca5d6e3b287883a7b/deployment/serve.py)，未运行模型或硬件。

```mermaid
sequenceDiagram
    participant C as 客户端与固定时间槽
    participant S as 策略服务与会话
    participant M as 本地动作邮箱
    C->>S: 建立会话并初始化上层计划
    S-->>C: 返回手部计划并保留上层引导
    par 上层更新
        C->>S: sys1 使用相机和本体观测
        S-->>C: 新任务周期的计划与缓存标识
        C->>M: 提交手部计划
    and 快速修正
        C->>S: sys0 使用有效引导和最新物理历史
        S-->>C: 返回快速臂动作块
        C->>M: 按时间检查并接纳臂计划
    end
    M-->>C: 按时取臂手指令执行
```

## 局限

报告的并发速率在单张 RTX 5090 上取得，不外推到别的 GPU。公开权重能支持对应的仿真场景和初始化；未在集合中核实论文的 System 0 真机检查点，也没有复现真机成绩。

## 关联页面

- [SageVLA-A2](./paper-sagevla-a2.md)：另一独立论文，不与 D0 合并。
- [直接力反馈控制](../methods/direct-force-feedback-control.md)：核对经典的反馈信号、控制目标与执行层。

## 参考来源

- [技术报告、项目页、源码、权重及研发手记归档](../../sources/papers/sagevla-d0-arxiv-2612-02556.md)。

## 继续阅读

- 先读[报告 §3.2](https://arxiv.org/html/2612.02556v2#S3.SS2) 与图 4，再看 [Dhow 研发手记](https://dhow.top/en/posts/d0.html) 的系统分层设想。
