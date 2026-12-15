---
type: entity
project_id: instinctmj-acp-supermimic
status: complete
updated: 2026-12-15
tags: [humanoid, unitree-g1, locomotion, mujoco]
summary: "在 mjlab 中重做 ACP 接触规划与跟踪流程，用 SuperMimic 的可微想象替代论文 PPO，并提供高程扫描和深度两路输入。"
code: https://github.com/project-instinct/InstinctMJ/tree/acp
code_scope: "acp 分支：src/instinct_mj/tasks/acp、src/instinct_mj/rl/acp 与 src/instinct_mj/scripts/acp"
project_distinction: "独立 ACP 接触条件跟踪、接触规划与目标到达模块；同仓 supermimic 节点记录感知跟踪和 AMP 跑酷，不重复登记整个 InstinctMJ 仓库。"
sources:
  - ../../sources/repos/instinctmj-acp.md
original:
  - ../../sources/repos/instinctmj-acp.md
related:
  - ../methods/whole-body-motion-tracking.md
  - ../tasks/stair-obstacle-perceptive-locomotion.md
  - ./paper-acp-humanoid-mobility.md
  - ./dataset-acp-g1-parkour-botworld.md
---

# InstinctMJ ACP + SuperMimic：G1 接触规划社区实现 | InstinctMJ ACP + SuperMimic: Community G1 Contact Planning

## 一句话定义

这个分支在 mjlab / MuJoCo Warp 中保留 ACP 的接触规划接口，用 SuperMimic 式动力学模型和可微展开替代原论文的 PPO 跟踪训练。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| PPO | Proximal Policy Optimization | ACP 原论文使用的策略优化法 |
| BPTT | Backpropagation Through Time | 沿想象轨迹跨步反传 |

## 为什么重要

能在同一框架下对照地形高程扫描和头部模拟深度。两路是策略观测选项，不代表配套 NPZ 已包含逐帧深度图或高程图。

## 核心原理

先让跟踪器执行参考接触；再用事后接触标签训练规划器，逐步切换到规划接触；最后由规划器持续出接触命令，区分参考跟踪和目标到达两个价值分支。高程版使用扫描输入，深度版另用卷积编码与视觉潜变量预测。阶段之间接续检查点。

```mermaid
flowchart LR
  D["动作、地形和接触参考"] --> S1["训练接触条件跟踪器"]
  S1 --> S2["学习规划与过渡到预测接触"]
  S2 --> S3["联合执行参考跟踪和目标到达"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
  participant R as ACP runner
  participant S as mjlab 环境
  participant W as 世界模型
  participant P as 接触规划器
  loop 训练迭代
    R->>S: env.step 采集仿真转移
    R->>W: wm_update 拟合动力学与接触
    opt 启用规划器的阶段
      R->>P: planner_update 用事后标签更新
    end
    R->>W: policy_update 展开想象并沿轨迹反传
  end
```

## 工程实践

先核对数据包的 23 关节顺序、地形碰撞体与接触掩码，再用固定任务和感知配置逐阶段验收。默认 23 关节，可切换 29 关节；不能把另一套 Isaac Lab 顺序的权重直接当成本分支检查点。

## 局限与风险

仓库代码为 CC BY-NC 4.0。此为社区实现，不是 ACP 或 SuperMimic 作者的官方实现，不继承论文成绩；没有运行训练、回放或真机验证。

## 关联页面

- [全身运动跟踪](../methods/whole-body-motion-tracking.md)
- [楼梯与障碍感知运动](../tasks/stair-obstacle-perceptive-locomotion.md)
- [ACP 原论文](paper-acp-humanoid-mobility.md)
- [BotWorld 配套数据](dataset-acp-g1-parkour-botworld.md)

## 参考来源

- [固定提交与审阅范围](../../sources/repos/instinctmj-acp.md)

## 推荐继续阅读

- [分支 README](https://github.com/project-instinct/InstinctMJ/blob/a79a54086d8f070cd6441607136dd8a237894f19/README.md)
