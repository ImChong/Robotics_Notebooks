---
type: entity
project_id: roto-motion-retargeting
code: https://github.com/qiayuanl/roto
institutions: [independent-maintainer]
tags: [motion-retargeting, trajectory-optimization, humanoid]
status: complete
updated: 2026-12-10
summary: "将同一段动作的全部帧放进一个稀疏序列二次规划，同时约束姿态、地面和相邻帧速度。"
original:
  - ../../sources/repos/roto-motion-retargeting.md
sources:
  - ../../sources/repos/roto-motion-retargeting.md
related:
  - ../overview/motion-retargeting-landscape-2026-h2.md
  - ../methods/robot-motion-retargeting-workflow.md
  - ../methods/trajectory-optimization.md
---

# roto：全片段运动重定向｜Whole-Trajectory Motion Retargeting for Humanoids

## 一句话定义

将同一段动作的全部帧放进一个稀疏序列二次规划，同时约束姿态、地面和相邻帧速度。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| SQP | Sequential Quadratic Programming | 反复求解约束二次子问题 |
| BVH | Biovision Hierarchy | 人体骨架动作格式 |
| QA | Quality Assurance | 检查轨迹和约束残差 |

## 为什么重要

| 项 | 内容 |
|---|---|
| 机构 | 独立维护者（GitHub: qiayuanl） |

它补齐[动作重定向工作流](../methods/robot-motion-retargeting-workflow.md)中的一环，也说明[轨迹优化](../methods/trajectory-optimization.md)的约束和验收条件应与下游任务对齐。

## 核心原理与验证

- 当前内置 Unitree G1 29 DoF 和智元 A3 Ultra T3.0；SOMA BVH 或 PARC 需要与本体配套的目标绑定资产，不是任意动作文件直接可用。
- 求解器按整段联合考察跟踪目标和关节、速度、固定肌腱、地面约束，与 FRDV 逐帧热启动是不同工程取舍。
- solve_clip 构建问题并求解，再计算 clip_qa，原子导出 qpos、fps、关节名及诊断。输出存在不代表无约束违例。

```mermaid
flowchart LR
    N0["动作与目标本体"]
    N1["构建全片段问题"]
    N2["稀疏 SQP"]
    N3["残差 QA 与 NPZ"]
    N0 --> N1 --> N2 --> N3
```

## 源码运行时序

```mermaid
sequenceDiagram
    participant C as roto CLI
    participant P as solve_clip
    participant S as SQP solver
    participant Q as QA 与 NPZ
    C->>P: 读取 clip 和 robot
    P->>S: build_problem 后求解
    S->>P: 返回全序列 qpos 与诊断
    P->>Q: 计算 clip_qa 并写入文件
```

## 结论

适合作为重视帧间平滑的运动学整形工具；不能把同一段演示的 jerk 或模拟 qpos 当作全库统计、真机闭环结果。先检验退出原因、约束残差、落脚和下游追踪再走批量。

## 工程实践

对同一目标先测一小批简单和困难动作，记录源 fps、关节名、碰撞距离、残差、耗时后再扩库；全片段离线成本单独计。

## 局限

该求解器的运动学可行不保证闭环可行，使用其他本体前要配齐绑定和约束。

## 关联页面

- [动作重定向与轨迹验收](../methods/robot-motion-retargeting-workflow.md)
- [同类方法或基线](./paper-fast-motion-retargeting-pipeline-humanoid.md)

## 继续阅读

- [四类工具的选择与验收](../overview/motion-retargeting-landscape-2026-h2.md)

## 参考来源

- [一手资料归档](../../sources/repos/roto-motion-retargeting.md)
- [2026 下半年动作重定向选型](../overview/motion-retargeting-landscape-2026-h2.md)
