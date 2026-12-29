---
type: entity
project_id: asid
arxiv: "2404.12308"
project: https://weirdlabuw.github.io/asid/
code: https://github.com/WEIRDLabUW/asid
status: complete
updated: 2026-12-29
tags: [paper, robotics, uw]
summary: "先在粗略模拟器训练信息性探索策略，再用一次真机探索辨识物理参数，更新模拟器优化下游任务策略。"
original:
  - ../../sources/papers/asid.md
sources:
  - ../../sources/papers/asid.md
  - ../../sources/sites/asid.md
  - ../../sources/repos/asid.md
related:
  - ../methods/sim2real-joint-sysid-experiment-design.md
  - ../methods/sim2real-transfer-workflow.md
---

# ASID：主动探索辨识仿真参数 / ASID: Active Exploration for System Identification in Robotic Manipulation

## 一句话定义

先在粗略模拟器训练信息性探索策略，再用一次真机探索辨识物理参数，更新模拟器优化下游任务策略。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| ASID | Active Exploration for System Identification | 主动探索辨识 |
| FIM | Fisher Information Matrix | 参数可辨识性的局部信息量 |
| CEM | Cross-Entropy Method | 采样优化控制参数 |

## 为什么重要

不准确的模拟器仍能提供有用的结构先验；将信息辨识、真实适配与闭环策略任务指标分离，可减少昂贵真机交互。

## 核心信息

| 项目 | 内容 |
| --- | --- |
| 机构 | 华盛顿大学（University of Washington） |
| 作者 | Marius Memmel、Andrew Wagenmaker、Chuning Zhu、Patrick Yin、Dieter Fox、Abhishek Gupta |
| 原文 | [arXiv](https://arxiv.org/abs/2404.12308v2) |

## 核心原理与流程总览

论文假定真实系统属于已知参数族，目标为最小化逆 Fisher 信息矩阵的迹（A-optimal design）；在未知参数的先验分布训练探索策略，以有限差分估计动力学对参数敏感性。收集单次真实探索轨迹，用相同动作序列与模拟预测误差做优化辨识，并据校正后的仿真用 PPO 或 CEM 获得任务策略。探索策略无需精确完成任务，但须使相关参数被激发；若参数不可辨识或模型族错设则无保证。代码奖励实现为梯度 Gram 矩阵迹并裁剪，不等同于精确求逆 Fisher 目标；公开训练入口用 SAC，而非论文正文举例 PPO。

```mermaid
flowchart TD
    A["先验参数粗仿真"] --> B["信息性探索策略"]
    B --> C["真机探索轨迹"]
    C --> D["优化辨识物理参数"]
    D --> E["更新模拟器并优化任务策略"]
    E --> F["真机部署任务"]
```

## 评测与对比

仿真表1：杆左/中/右质心下 tilt 为 0.00° / 0.72° / 0.00°；球击目标成功率 28.00±9.7%，DR 为 8.75±1.5%。真机 Franka Panda＋双 D455 色阈值点云，杆平衡 6/9（2/3、1/3、3/3），DR 0/9；shuffleboard 7/10（近4/5、远3/5），DR 3/10。质心接近中心有歧义。一次探索轨迹数据不等于无需真实数据或整个流程只需一回合。

## 结论

**关键是明确从仿真保留什么、真机需要额外修正什么。**

1. 针对未知参数设计激励，不能仅看轨迹覆盖。
2. 将参数拟合误差与下游策略成功率分别报告。
3. 保持探索安全边界并在独立工况做验收。

## 工程实践

train.py 的 Hydra run_experiment → make_vec_env → SAC.learn，ASIDRewardWrapper.estimate_loss_grad 从同一 full_state 分别扰动 +delta/-delta 参数并 step，get_reward 计算 trace(grad.T @ grad) 后裁剪；LoggerCallback 评估及保存策略。实测此代码路径仅文档/源代码核查，不运行训练。

## 源码运行时序图

```mermaid
sequenceDiagram
    participant T as train.py
    participant S as SAC.learn
    participant W as ASIDRewardWrapper
    participant E as MuJoCo env
    T->>S: make_vec_env and learn
    S->>W: get_reward
    loop Parameter finite differences
        W->>E: Restore state and vary parameter
        E-->>W: Next observations
    end
    W-->>S: Gradient Gram trace clipped reward
    S-->>T: Save policy
```

以固定提交的[源码归档](../../sources/repos/asid.md)为依据；运行路径为已发布子集，而非论文所有真机实验。

## 局限与风险

公开仓库只是 Fisher objective 和杆摩擦/惯量探索训练；未见完整真机辨识和下游执行入口或权重。无顶层 LICENSE（仅 Franka 资产许可证），商用前核对。相机标定与物体状态估计、参数范围和安全探索均为前提。

## 关联页面

- [sim2real-joint-sysid-experiment-design](../methods/sim2real-joint-sysid-experiment-design.md)
- [sim2real-transfer-workflow](../methods/sim2real-transfer-workflow.md)
- [纵深路线](../../roadmap/depth-sim2real.md)

## 参考来源

- [论文归档](../../sources/papers/asid.md)
- [项目页归档](../../sources/sites/asid.md)
- [代码归档](../../sources/repos/asid.md)

## 推荐继续阅读

- [完整原文与附录](https://arxiv.org/html/2404.12308v2)
