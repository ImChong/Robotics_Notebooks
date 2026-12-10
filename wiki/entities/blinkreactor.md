---
type: entity
project_id: blinkreactor
code: https://github.com/RoboticsResearchHubVN/blinkReactor
institutions: [independent-maintainer]
tags: [motion-retargeting, humanoid, world-model, mujoco]
status: complete
updated: 2026-12-10
summary: "复现 ReActor 的双层参考修正与跟踪流程，并从 MuJoCo Warp 回放导出 G1 实际仿真轨迹。"
original:
  - ../../sources/repos/blinkreactor.md
sources:
  - ../../sources/repos/blinkreactor.md
related:
  - ../overview/motion-retargeting-landscape-2026-h2.md
  - ../methods/robot-motion-retargeting-workflow.md
  - ../methods/trajectory-optimization.md
---

# blinkReactor：可微世界模型复现 ReActor｜Physics-Aware Humanoid Motion Retargeting

## 一句话定义

复现 ReActor 的双层参考修正与跟踪流程，并从 MuJoCo Warp 回放导出 G1 实际仿真轨迹。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| EMA | Exponential Moving Average | 平滑评测及导出使用的策略参数 |
| NPZ | NumPy Zip Archive | 保存仿真回放及逐段动作 |
| DoF | Degrees of Freedom | 关节活动自由度 |

## 为什么重要

| 项 | 内容 |
|---|---|
| 机构 | 独立维护团队（Robotics Research Hub Vietnam） |

它补齐[动作重定向工作流](../methods/robot-motion-retargeting-workflow.md)中的一环，也说明[轨迹优化](../methods/trajectory-optimization.md)的约束和验收条件应与下游任务对齐。

## 核心原理与验证

- 这是社区复现而非原 ReActor 作者的正式实现。外层修正参考偏移，内层用仿真轨迹拟合可微世界模型并更新跟踪策略。推荐配方含 EMA 与参考偏移近端锚定。
- evaluate 可记录选定检查点的 rollout，导出器输出逐段 50 Hz 的根位置、wxyz 根四元数、关节量；可选 CSV 过滤模式检查存活和残余辅助力。
- 残余辅助力参与了部分模拟；保留低辅助力输出不等于已经在无辅助硬件复现。不要把下游 InstantTrack 的 sim-to-sim 回放当成这条训练管线的实机通过率。

```mermaid
flowchart LR
    N0["人体动作"]
    N1["上层修正与下层跟踪"]
    N2["检查点仿真回放"]
    N3["筛选并导出下游参考"]
    N0 --> N1 --> N2 --> N3
```

## 源码运行时序图

```mermaid
sequenceDiagram
    participant T as train.py
    participant W as 仿真与世界模型
    participant E as evaluate.py
    participant X as export_retarget.py
    T->>W: 用采样的转移拟合模型并更新策略
    W->>T: 保存检查点与 EMA 策略
    T->>E: 读取指定检查点
    E->>X: 写入记录的仿真 rollout
    X->>X: 逐段生成 50 Hz NPZ 和可选筛选 CSV
```

## 结论

适合给下游跟踪器准备目标本体参考，验收时应分开核对仿真回放、残余辅助力、跨模拟器和真机结果；不要用训练迭代数替代这些检查。

## 工程实践

按作者配方固定本体、自碰撞和摩擦参数；回放同一检查点前后，分别记录跌倒、追踪误差和每段残余力占体重的比例。

## 局限

模拟输出可能依赖残余根部辅助力，且源动作与衍生物另有授权。不能据此保证实机安全或长期稳定。

## 关联页面

- [动作重定向与轨迹验收](../methods/robot-motion-retargeting-workflow.md)
- [同类方法或基线](../methods/reactor-physics-aware-motion-retargeting.md)

## 继续阅读

- [四类工具的选择与验收](../overview/motion-retargeting-landscape-2026-h2.md)

## 参考来源

- [一手资料归档](../../sources/repos/blinkreactor.md)
- [2026 下半年动作重定向选型](../overview/motion-retargeting-landscape-2026-h2.md)
