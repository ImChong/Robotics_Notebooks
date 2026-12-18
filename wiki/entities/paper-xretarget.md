---
type: entity
project_id: paper-xretarget
status: complete
updated: 2026-12-18
tags: [paper, motion-retargeting, humanoid, contact, unitree-g1]
arxiv: "2612.23821"
paper: https://arxiv.org/abs/2612.23821v1
project: https://sakuborder.github.io/XRetarget/
summary: "XRetarget 把标定相对连杆旋转、根位移和足底支撑时序迁移到另一台人形机器人，再按目标机几何约束求解离线关节参考。"
original: ../../sources/papers/xretarget_arxiv_2612_23821.md
sources:
  - ../../sources/papers/xretarget_arxiv_2612_23821.md
related:
  - ../methods/robot-motion-retargeting-workflow.md
  - ../methods/trajectory-optimization.md
  - ../methods/whole-body-motion-tracking.md
---

# XRetarget：用连杆方向与足底接触时序跨人形机器人迁移动作 | Cross-Robot Humanoid Motion Retargeting via Transfer of Link Orientations and Foot-Contact Timing

## 一句话定义

把一台人形机器人的现成动作变成另一台的关节参考：尽量保留姿态和哪一只脚何时撑地，但让新机器人按自己的腿长、关节范围和体积决定脚落在哪里。

## 英文缩写速查

| 缩写 | 含义 | 这里的角色 |
| --- | --- | --- |
| IK | 逆运动学 | 从目标机标定骨架得到优化初值 |
| SQP | 序列二次规划 | 分窗求解带约束的参考轨迹 |
| MPBPE | 平均身体点位置误差 | 表 1 使用根相对位置，按身高归一 |

## 为什么重要

源机器人的脚踝坐标同时编码了动作意图和它自己的身体尺寸。逐帧把缩放坐标硬贴到另一台机器人，可能让脚入地或连杆相撞。XRetarget 在正式求解里跟踪标定相对方向，不要求全身关键点复刻源坐标；目标几何仍须显式检查。这个区分尤其适合只有机器人参考轨迹、拿不到原始人体数据的场景。

## 核心机制

```mermaid
flowchart TD
    A["源机器人动作与两机标定骨架"] --> B["提取相对连杆旋转、根位移、足底接触帧"]
    B --> C["使用目标体段几何构造骨架并做逐帧 IK"]
    C --> D["带离地、自碰撞及关节约束的分窗轨迹优化"]
    D --> E["对齐并混合重叠窗，检查局部违规"]
    E --> F["必要时固定边界并局部修补"]
    F --> G["输出目标机根位姿与关节参考"]
    G --> H["独立训练和评估动作跟踪策略"]
```

- **迁移参考**：从各对应连杆的标定姿态得到相对旋转；按两机身高比例调整根位移；按源足底点高度和速度判定接触帧，但不复制源落脚坐标。
- **优化目标与约束分开**：目标项拟合方向、根位移、足底支撑及对 IK 初值的平滑修正。离地间隙、非许可连杆对的自碰撞、关节位置与速度进入约束；带松弛的分窗解及拼窗结果仍要复查与局部修补，不承诺所有帧无违规。
- **位置用在哪里**：目标标定骨长参与构造 IK 初始化所用的参考骨架，初始化之后不再把这些连杆节点位置作为主目标追踪。

## 实验与结果

| 证据 | v1 作者报告 | 应如何解读 |
| --- | --- | --- |
| 几何有效性，表 1 | 6 台人形、34 段动作、30 个有向跨机配对，共 1,020 次；有效 1,017 次，最高基线 HHTools 为 538 次 | 有效序列允许至多 10% 的帧失败；不是零违规，也不是真机成功率 |
| 接触与参考一致性，表 1 | 滑步帧占比 7.6%，足接触 F1 为 0.90；MPBPE 为身高的 2.27% | MPBPE 只在 68 个有 Unitree 人工整理参考的迁移上评估 |
| 跟踪，表 3 和图 4 | H1-2→G1 的跟踪完成率为 95.0%（带随机化仿真）、99.0%（MuJoCo sim2sim）；作者在物理 G1 上展示从 H1-2 及 K1 迁来的参考动作 | 真机是部署演示，不能把仿真完成率写成真机成功率 |
| 耗时，§4.1 | Intel Xeon Platinum 8260 单核上，180 帧窗口中位用时 77.8 秒 | 离线产线的局部窗口耗时，不是控制时延 |

## 与其他工作对比

和 [GMR 的 IK 路线](../methods/motion-retargeting-gmr.md)相比，XRetarget 将目标点位置主要留在 IK 初值阶段，正式分窗优化以连杆方向和足底支撑时序为引导，显式检查目标几何。与 [OmniRetarget](./paper-hrl-stack-03-omniretarget.md) 的人、物、地形交互重定向不同，本论文的接触范围限于平地足底。

## 结论

想复用异构机器人的旧动作，优先保持姿态和支撑节奏，不必保持源机的绝对落脚点。

- 离线参考先分别验收穿地、自碰撞和滑步；有效序列的门槛不等于逐帧零违规。
- 拼窗后仍需要重新检查几何和速度约束。
- 几何通过后再测闭环跟踪与真机，不用仿真率代替真机试验。

## 工程实践

沿[动作重定向工作流](../methods/robot-motion-retargeting-workflow.md)先做几何验收，再通过[全身动作跟踪](../methods/whole-body-motion-tracking.md)另测收敛、抗扰和真机可执行性。对比[轨迹优化](../methods/trajectory-optimization.md)时，应逐项区分姿态与支撑拟合、几何硬约束、数值松弛及拼窗修补。

## 局限

这里只求运动学参考，不对力矩或动态平衡作保证；作者只考虑平地足接触，排除了六段跌倒起身动作，不支持把手撑、物体接触或复杂地形当成已验证能力。作者项目页的 Code 标为 Coming soon；图中流程来自论文 §3，不是公开源码的运行时序。

## 关联页面

- [动作重定向纵深路线](../../roadmap/depth-motion-retargeting.md)：Stage 3 对比几何优化和物理感知方法。

## 参考来源

- [arXiv v1 与作者项目页的一手资料归档](../../sources/papers/xretarget_arxiv_2612_23821.md)

## 继续阅读

- [论文全文 §3–4](https://arxiv.org/html/2612.23821v1#S3)：先看目标函数与约束，再对照表 2 中去掉足底支撑和去掉修补的两组消融。
- [作者项目页](https://sakuborder.github.io/XRetarget/)：看同一参考在不同本体上的对照与 G1 演示。
