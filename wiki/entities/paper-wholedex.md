---
type: entity
project_id: wholedex
arxiv: "2612.13359"
tags: [paper, humanoid, dexterous-manipulation, loco-manipulation, motion-retargeting]
status: complete
updated: 2026-12-14
original:
  - ../../sources/papers/wholedex_arxiv_2612_13359.md
sources:
  - ../../sources/papers/wholedex_arxiv_2612_13359.md
related:
  - ../tasks/loco-manipulation.md
  - ../methods/robot-motion-retargeting-workflow.md
  - ./paper-whole-body-dexterity.md
summary: "把单目人体视频的身体动作和目标机械手的抓取分开生成，用手相对于物体的位姿把两者组合成可供策略跟踪的参考轨迹。"
---

# WholeDex：以手部位姿连接人体视频与全身灵巧操作 | Hand Pose as an Interface for Whole-Body Dexterous Interaction Generation from Human Videos

## 一句话定义

WholeDex 不追踪原视频的物体轨迹。它重定向人体动作，再使用目标机器人手对目标物体的离线抓取，生成身体、手指、物体及接触状态的联合参考。

作者：Hok Wai Tsui、Yinhuai Wang、Ping Tan。单位：香港科技大学、Shenzhen Loop Area Institute（SLAI）。

## 英文缩写速查

| 缩写 | 英文或正式名称 | 含义 |
| --- | --- | --- |
| GMR | General Motion Retargeting | 将估计的人体动作转为目标机器人身体参考 |
| IK | Inverse Kinematics | 根据手部目标反求可行的机器人关节配置 |
| MJPE | Mean Joint-Position Error | 跟踪过程中关节位置与本方法参考的平均偏差 |

## 为什么重要

原视频中的人的手、物体尺寸和抓法不一定适用于机器人。将身体动作与抓取分开，可更换兼容物体和对应抓取，不必重新估计同一个人的动作，也不必假设对象在原视频里出现过。

## 核心机制与方法

1. 从单目视频估计并重定向全身动作；视觉语言模型标出每只手何时拿起、搬运和放置。
2. 根据目标物体网格和机器人手，独立合成手指配置、相对抓取位姿和物体稳定落地姿态。
3. 搬运时由手位姿反推物体位姿；双手若给出不同预估，就对齐同一个物体位姿。物体受桌面支撑时，先固定高度和倾角，再调整平面位置与朝向。
4. 对不满足约束的帧细化身体与物体配置，约束关节范围并减小非预期碰撞及时间跳变；再补全过渡帧。下游另训练跟踪策略，不是在线视频到控制器。

```mermaid
flowchart LR
  vid["单目人体视频"] --> body["重定向全身动作并分手标记接触"]
  mesh["目标物体网格与机器人手"] --> grasp["合成抓取与稳定支撑姿态"]
  body --> pose["手相对物体位姿"]
  grasp --> pose
  pose --> opt["构造共享物体位姿并细化不一致帧"]
  opt --> ref["全身、手指、物体和接触参考"]
  ref --> track["另行训练跟踪策略"]
```

## 实验与评测

- **仿真：** 表 I 使用 Wan 生成的人体视频，单手、双手各 30 段。Unitree G1 配 Inspire 手，共用 BeyondMimic 跟踪框架与匹配训练配置。WholeDex 原配置单手与双手的平均穿透比例分别为 0.163% 和 0.096%，参考接触保持率为 100.00% 和 99.92%。接触保持按标注帧的手距物体表面判定，并不是实测接触力或任务成功率。
- **跟踪：** 包含换物体版本在内，各 WholeDex 配置的物体平均位置误差低于 2.4 cm；比较的是策略对各自参考的误差，不是对同一真实物体轨迹的误差。双手组的物体平滑性并非优于所有对照。
- **真机：** 图 5 是 G1 配 BrainCo 手的双手扫地演示，涉及行走与持物。论文未报告该真机配置的批量试验次数或成功率，不能与 Inspire 手仿真结果合并。
- **耗时：** 在动作和抓取先验都已准备好的前提下，成功参考的平均生成耗时约为单手 147 秒、双手 258 秒；这不是端到端预处理时间，也不是部署控制时延。

## 与其他方法对比

表 I 对照 GRAIL 和 CARI4D-GMR：两者保留从视频重建的物体轨迹，WholeDex 用目标机器人抓取反推物体轨迹。在表 II 的重建轨迹消融中，零穿透与零接触同时出现，原因是手和物体分离；因此不能单独用穿透率验收。名称相近的 [Whole-body Dexterity](./paper-whole-body-dexterity.md) 是另一篇论文（arXiv:2610.22184），不要合并成同一项目。

## 工程实践与局限

应把视频动作与接触标注、抓取质量、参考几何和物理跟踪拆开检查。换物体仍需网格、兼容抓取及约束，不等于从任意视频自动得到安全可部署的策略。目前未核实 WholeDex 官方源码、公开策略或数据；上图是论文方法流程，不是代码运行时序。

## 结论

WholeDex 的关键是用手和物体的相对位姿保留抓取关系，让同一身体动作可以与兼容的抓法和物体重新组合；当前证据以仿真和单项真机演示为主。

## 关联页面

- [全身移动操作](../tasks/loco-manipulation.md)
- [机器人动作重定向工作流](../methods/robot-motion-retargeting-workflow.md)
- [Whole-body Dexterity](./paper-whole-body-dexterity.md)

## 参考来源

- [论文与通读记录](../../sources/papers/wholedex_arxiv_2612_13359.md)
- [arXiv v1 正文](https://arxiv.org/html/2612.13359v1)

## 推荐继续阅读

- [WholeDex §III–IV](https://arxiv.org/html/2612.13359v1)
