---
type: entity
project_id: robotmover
arxiv: "2502.05271"
doi: "10.1109/TRO.2026.3723958"
venue: IEEE Transactions on Robotics
project: https://easypapersniper.github.io/projects/robotMover/robotMover.html
tags: [paper, loco-manipulation, imitation-learning, sim2real, quadruped, spot]
status: complete
updated: 2026-12-03
summary: "把人类动捕示范转为人—物交互链，用接触门控的模仿奖励训练 Spot 在稳定抓持后移动椅子、桌子和立式物体。"
related:
  - ../tasks/loco-manipulation.md
  - ../tasks/manipulation.md
  - ../methods/ppo.md
  - ./omomo-dataset.md
  - ./genesis-sim.md
  - ./paper-pushmimic.md
original:
  - ../../sources/papers/robotmover-arxiv-2502-05271.md
sources:
  - ../../sources/papers/robotmover-arxiv-2502-05271.md
  - ../../sources/sites/robotmover.md
---

# RobotMover：从人类示范中学习移动大件物体｜RobotMover: Learning to Move Large Objects From Human Demonstrations

## 一句话定义

用跨形体的交互链把人类搬动家具的接触与运动关系变成模拟奖励，使装有机械臂的 Spot 在已建立接触后协调底座与臂，跟踪物体速度指令。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| PPO | Proximal Policy Optimization | 训练本体感知速度跟踪策略 |
| SD | Simplified Dynamics | 与 Spot 的速度、臂位姿接口对齐 |
| FD | Full Dynamics | 仿真中直接控制所有电机的设置 |
| RL-EE | Reinforcement Learning with End-Effector Reference | 使用末端参考的学习对照 |

## 为什么重要

大件操作不只追踪夹爪；人和机器人都要配合基座运动、保持接触和避免碰撞，但不能逐关节照抄。RobotMover 在 [移动操作](../tasks/loco-manipulation.md) 中保留物体、身体和接触的相对结构，不要求人和 Spot 有同样的腿或骨架。

## 核心原理

1. **选取示范。** [OMOMO](omomo-dataset.md) 中取椅子 50、桌子 30、立式物体 40 条人—物动捕轨迹。链从身体根部沿主接触一侧的肩、肘、腕与接触点连至物体根部；机器人侧按接触建立对应链。
2. **把链差转成奖励。** 式 (3) 将物体状态差与物体平面坐标系下的链段差结合，提高近物体链段的权重；式 (4) 用接触力是否为正对指数模仿奖励门控。它不是对人类测得力矩做监督；辅助惩罚还约束姿态和动作变化等。
3. **训练和部署接口分开。** 在 [Genesis](genesis-sim.md) 用 [PPO](../methods/ppo.md) 和质心初始高度、物体初始位姿/质量/摩擦随机化训练，物体类别内不同时随机几何形状。Actor 读物体平面速度命令、机器人本体感觉和抓持接触标志，不读物体实际姿态、速度或视觉帧；Critic 在训练时另有物体状态。简化接口 13 维（根部速度 6 + 臂相关目标 7），全动力学 19 维关节目标只用于另设的仿真验证。

### 流程总览

```mermaid
flowchart LR
  demo["OMOMO 人—物动捕"] --> hc["主接触侧示范链、物体轨迹"]
  sim["Genesis 随机化仿真"] --> rc["机器人接触链、物体状态"]
  hc --> reward["接触门控的交互链奖励"]
  rc --> reward
  reward --> train["按物体类别训练 PPO"]
  train --> actor["20 Hz Spot 策略"]
  planner["操作员或规划器给物体速度"] --> actor
  state["Spot 本体状态与接触标志"] --> actor
  actor --> output["底座速度与臂目标"]
```

## 实验与评测

| 设置 | 论文报告 | 边界 |
|---|---|---|
| 仿真轨迹跟踪 | 椅子例中 RobotMover 0.79 ± 0.04，RL-IK 0.55 ± 0.06 | 这是跟踪分数，不是成功率；简化和全动力学接口不能混算。 |
| Spot 真机 | 报告的最大稳定物体速度为 0.75 m/s、0.5 rad/s；重桌与重架中本法的多样性测试可超过 50% | 先人工遥操作形成稳定抓持；速度测试要求稳定 8 秒且至少 4/5 次成功，不是额定载荷或无条件移动极限。 |
| 系统演示 | 垃圾车运输由操作员发物体速度；三把椅子重排用 2 Hz 启发式给速度 | 椅子位置用末端位置近似，假定路径无障碍，每次抓下一把仍需遥操作。 |
| 双臂示范 | 单 Spot 仿真把两链取中点，对称 0.66 ± 0.10、非对称 0.35 ± 0.07；双单臂机器人协同 0.70 ± 0.14 | 两臂角色不对称时不宜纯取平均；未验证双机器人真机。 |

### 方法对比

RL-EE 只用末端参考，仿真部分设置接近本法，但真机可能出现不合适的臂姿。RL-IK 的局部末端目标没有直接约束物体的全局移动。简化后的交互图 RL-IG 更密集，而 RobotMover 只保留主要接触链；结果不能证明所有稠密图表示都更差。

## 结论

交互链在所测对象类别内支持 Spot 接触后的移动，未解决自主接近和抓取。

- 把抓取建联、稳定移动和目标摆放分别计分。
- 对不同类别分开训练和汇报，不把类别内变化视作跨类别通用。
- 对照近物体链段、接触门控和没有完整链的基线。
- 上层规划先区分位置到达与方向对齐，并另测障碍与接触丢失。

## 工程实践

Spot 真机接口测试宜从稳定抓持、清空路径和低速度开始，分别记录末端接触丢失、物体端点误差与底座/手臂动作。真机从简化仿真策略直接迁移，不能拿 19 维仿真关节输出直接替代底层接口。

## 源码运行时序图

不适用。截至 2026-12-03，[作者项目页](../../sources/sites/robotmover.md)未列 RobotMover 的可运行实现、策略权重；上方是论文流程，不是源码调用图，未重新运行仿真或真机。

## 局限

按物体类别训练、无视觉低层反馈，而且真机以人工建立稳定抓持开始。代表性长程视频不是无人干预的完整流程认证。形状、抓持接触和受力差异明显的新品类要重新评估，不能仅依靠质量与摩擦随机化覆盖。

## 参考来源

- [arXiv v2 全文与期刊 DOI](../../sources/papers/robotmover-arxiv-2502-05271.md)
- [作者项目页及开放状态](../../sources/sites/robotmover.md)

## 关联页面

- [移动操作任务](../tasks/loco-manipulation.md)与[操作任务](../tasks/manipulation.md)：接触后的整机协调。
- [移动操作纵深 Stage 2](../../roadmap/depth-loco-manipulation.md)：无机器人示范接口。
- [PushMimic](paper-pushmimic.md)：另一个身体形态和任务设定下的推动方法。

## 推荐继续阅读

先读 §IV 图 3–5 与式 (3)–(4)，再看 §VI-C–F 和附录算法 1，区分接触后控制、上层规划和人工干预。
