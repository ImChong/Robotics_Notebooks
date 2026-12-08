---
type: entity
project_id: safety-conditioned-motion-tracking
arxiv: "2612.03087"
project: https://amazon-far.github.io/safe_motion_tracking/
code: https://github.com/amazon-far/safe_motion_tracking
status: complete
updated: 2026-12-08
tags: [paper, humanoid, motion-tracking, nvidia, stanford, uc-berkeley]
summary: "先学无障碍参考动作，再用距离观测、碰撞惩罚和概率终止训练 G1 适应障碍。"
original:
  - ../../sources/papers/safety_conditioned_motion_tracking_arxiv_2612_03087.md
  - ../../sources/repos/amazon-far-safe-motion-tracking.md
sources:
  - ../../sources/papers/safety_conditioned_motion_tracking_arxiv_2612_03087.md
  - ../../sources/repos/amazon-far-safe-motion-tracking.md
related:
  - ../methods/whole-body-motion-tracking.md
  - ../tasks/humanoid-locomotion.md
  - ./holosoma.md
---

# 安全条件化的人形机器人动作跟踪 | Safety-Conditioned Motion Tracking for Humanoid Robots

## 一句话定义

先学无障碍参考动作，再用距离观测、碰撞惩罚和概率终止训练 G1 适应障碍。

### 论文与项目

| 项 | 内容 |
|---|---|
| 机构 | Daniel Morton、Marco Pavone、Carmelo Sferrazza、Koushil Sreenath；Amazon FAR、斯坦福大学、加州大学伯克利分校、NVIDIA Research |
| 原文 | [arXiv 2612.03087v1](https://arxiv.org/abs/2612.03087v1) |
| 项目 | [官方项目页](https://amazon-far.github.io/safe_motion_tracking/) |

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| WBT | Whole-Body Tracking | 全身动作跟踪 |
| CBF | Control Barrier Function | 用于方法对照的控制障碍函数 |

## 为什么重要

传统动作模仿并不知道场地边界。把环境约束输入同一个跟踪策略，可检查什么时候必须放弃参考精度换取避障。

## 核心机制与流程

把手、足、膝、肘、骨盆和躯干近似成 10 个观测球；用最近障碍的平滑距离构造近接程度、变化率和梯度，已知参考时还输入预测近接。训练惩罚和评测另用 46 球模型。先训练普通专家，零初始化第一层新增权重后引入近接观测，再经历碰撞惩罚与按约束违规幅值概率终止两个阶段。障碍采样按未来参考位置制造有意义的冲突，同时保留空场景以减少跟踪退化。

```mermaid
flowchart LR
    A["无障碍参考轨迹"] --> B["训练普通跟踪专家"]
    B["训练普通跟踪专家"] --> C["添加近接观测和障碍采样"]
    C["添加近接观测和障碍采样"] --> D["先惩罚再引入概率终止"]
    D["先惩罚再引入概率终止"] --> E["输出避障条件化跟踪策略"]
```

## 源码运行时序图

固定源码的 ROS 2 启动入口载入跟踪及恢复 ONNX、参考动作二进制和机器人模型。真机用动捕桥提供骨盆与障碍信息；仿真模式则用模拟数据。两个跟踪模型输入口径需分清：名义模型为 154 维，带安全条件的跟踪模型为 224 维；没有有效障碍场景时，不应把成功输出命令当成安全监控有效。

```mermaid
sequenceDiagram
    participant S as 状态机与机器人状态
    participant M as 动捕桥或仿真场景
    participant P as onnx_policy_node
    participant O as ONNX Runtime
    participant H as 设备接口
    S->>P: 使能与本体状态
    M->>P: 根状态与障碍场景
    P->>P: 读参考帧并组装观测
    alt 跟踪模式
        P->>O: 跟踪模型推理
    else 恢复模式
        P->>O: 恢复模型推理
    end
    O-->>P: 策略动作
    P->>H: 发布关节目标
```

## 实验与评测

论文表 II 在 8 段 LAFAN1 参考上比较三种障碍几何，指标是**约束违规距离的时间积分（m·s）**，不是碰撞概率。

| 障碍类型 | 名义策略 | 惩罚阶段 | 加入概率终止 | 论文报告平均降幅 |
|---|---:|---:|---:|---:|
| 球 | 1.75 | 0.46 | 0.06 | 97.35% |
| 圆柱（未见几何） | 1.95 | 0.37 | 0.07 | 97.62% |
| 箱形边界（未见几何） | 20.00 | 1.54 | 0.27 | 99.40% |

右列为论文表 II 的逐动作百分比均值，不能直接用表内已舍入的均值重算。高动态冲刺在球形障碍下的降幅是 86.02%，弱于平均。真机仅报告 G1 在 3 m × 4 m 工作区追踪一段舞蹈动作，使用动捕跟踪骨盆和被移动的路锥；没有证明机载 RGB-D 或 LiDAR 能达到同样效果。

## 与其他工作对比

普通专家不观察障碍；论文还在满足模型假设的受限设置中比较基于模型的安全过滤器，不把该比较外推到所有接触模式。

## 工程实践

先用空场景作为回归基线，再以相同参考、不同障碍形态重复测试；区分偏离参考、碰撞幅值和中止原因。

## 局限与工程提示

训练得到的避障行为不是形式安全保证。首先在仿真分别记录穿透深度、工作区超限、跟踪误差与恢复；真机演示的外部动捕依赖要单独列出。

## 结论

这是提高障碍下动作跟踪能力的训练方法，不是对任意真机部署条件作安全保证。

## 关联页面

- [全身动作跟踪](../methods/whole-body-motion-tracking.md)
- [人形机器人行走](../tasks/humanoid-locomotion.md)
- [Holosoma](./holosoma.md)

## 参考来源

- [原文与官方资源归档](../../sources/papers/safety_conditioned_motion_tracking_arxiv_2612_03087.md)
- [固定源码、ROS 2 接口及部署边界](../../sources/repos/amazon-far-safe-motion-tracking.md)

## 推荐继续阅读

- [BeyondMimic](https://beyondmimic.github.io/)
