---
type: entity
project_id: safety-conditioned-motion-tracking
arxiv: "2612.03087"
project: https://amazon-far.github.io/safe_motion_tracking/
code: https://github.com/amazon-far/safe_motion_tracking
status: complete
updated: 2026-12-05
tags: [paper, humanoid, motion-tracking, nvidia, stanford, uc-berkeley]
summary: "先学无障碍参考动作，再用距离观测、碰撞惩罚和可恢复终止规则训练 G1 适应障碍。"
original:
  - ../../sources/papers/safety_conditioned_motion_tracking_arxiv_2612_03087.md
sources:
  - ../../sources/papers/safety_conditioned_motion_tracking_arxiv_2612_03087.md
related:
  - ../methods/whole-body-motion-tracking.md
  - ../tasks/humanoid-locomotion.md
  - ./holosoma.md
---

# 安全条件化的人形机器人动作跟踪 | Safety-Conditioned Motion Tracking for Humanoid Robots

## 一句话定义

先学无障碍参考动作，再用距离观测、碰撞惩罚和可恢复终止规则训练 G1 适应障碍。

## 核心信息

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

```mermaid
sequenceDiagram
    participant I as 参考动作和普通跟踪检查点
    participant R as st_rl/safe_tracking/train.py
    participant A as 训练后导出 ONNX 和 motion.bin
    participant O as st_ws 的 deploy.launch.py
    I->>R: 加载输入与配置
    R-->>A: 生成结果
    A->>O: 传递产物
    Note over O: 仿真或真机状态机调用策略
```

## 实验与评测

论文在 8 段 LAFAN1 参考上比较三种障碍几何。摘要的 97% 指困难仿真场景中预期约束违规幅值的降低，不是碰撞概率、安全率或真机通过率。真机 G1 演示用动捕得到骨盆和路锥位置，展示小工作区内的动态跟踪；没有证明仅凭机载视觉或 LiDAR 可达到同样效果。

## 方法对比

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

## 推荐继续阅读

- [BeyondMimic](https://beyondmimic.github.io/)
