---
type: entity
project_id: roto-motion-retargeting
code: https://github.com/qiayuanl/roto
institutions: [independent-maintainer]
tags: [motion-retargeting, trajectory-optimization, humanoid]
status: complete
updated: 2026-12-11
summary: "将同一段动作的全部帧放进一个稀疏序列二次规划，同时约束姿态、地面和相邻帧速度。"
original: ../../sources/repos/roto-motion-retargeting.md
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

- 内置 Unitree G1 29 自由度（球形手）与智元 A3 Ultra T3.0（闭拳）。SOMA BVH 依赖目标绑定与用户自备 BONES-SEED 生成的 SOMA 骨架；PARC 使用独立绑定和地形，不需要 SOMA 骨架。
- 整段轨迹联合优化。关节范围、限位固定肌腱、铰链速度和地面是硬约束；自碰撞和接触稳定采用代价，不保证零穿透或零滑移。可行性仍要看求解器容差与残差。
- 输出为 30 Hz 的 NPZ，含根位置、wxyz 根四元数、铰链角、关节顺序、退出原因和质量记录；这是跟踪策略的参考轨迹，不是真机控制命令。

```mermaid
flowchart LR
    N0["动作与目标本体"]
    N1["构建全片段问题"]
    N2["稀疏 SQP"]
    N3["残差 QA 与 NPZ"]
    N0 --> N1 --> N2 --> N3
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant C as roto.cli.main
    participant R as SOMA or PARC reader
    participant P as retarget.clip.solve_clip
    participant S as retarget.solver
    participant Q as ocp HPIPM
    C->>R: 载入动作和机器人绑定
    R-->>C: 返回 Clip
    C->>P: 调用 solve_clip
    P->>S: build_problem 后调用 solve
    loop 全片段 SQP
        S->>Q: solve_step 求解二次子问题
        Q-->>S: 返回候选增量
        S->>S: 可行性线搜索
    end
    S-->>P: 返回 qpos 和诊断
    P->>P: clip_qa 后原子写入 NPZ
    P-->>C: 返回摘要记录
```

## 结论

适合作为重视帧间平滑的运动学整形工具；不能把同一段演示的 jerk 或模拟 qpos 当作全库统计、真机闭环结果。先检验退出原因、约束残差、落脚和下游追踪再走批量。

## 工程实践

对同一目标先测一小批简单和困难动作，记录源 fps、关节名、碰撞距离、残差、耗时后再扩库；全片段离线成本单独计。

无外部动作数据时可用官方合成算例 `uv run python examples/synthetic_source.py`。README 预期 G1 的 `qpos` 形状为 `(30, 36)`；这是合成目标算例，不是实机回放，本次未运行。

## 局限

该求解器的运动学可行不保证闭环可行，使用其他本体前要配齐绑定和约束。官方对照画廊挑选了能暴露具体缺陷的片段；各工具用自身模型求解，统一在 roto 模型上测量。示例不能推广为全库或真机排名。

## 关联页面

- [动作重定向与轨迹验收](../methods/robot-motion-retargeting-workflow.md)
- [同类方法或基线](./paper-fast-motion-retargeting-pipeline-humanoid.md)

## 继续阅读

- [四类工具的选择与验收](../overview/motion-retargeting-landscape-2026-h2.md)

## 参考来源

- [一手资料归档](../../sources/repos/roto-motion-retargeting.md)
- [2026 下半年动作重定向选型](../overview/motion-retargeting-landscape-2026-h2.md)
