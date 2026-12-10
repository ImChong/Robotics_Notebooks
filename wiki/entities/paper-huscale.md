---
type: entity
project_id: huscale-keypointvla
arxiv: "2611.36260"
code: https://github.com/GuanyuCai-SJTU/Huscale
project: https://guanyucai-sjtu.github.io/huscale-project-page/
tags: [paper, loco-manipulation, synthetic-data, humanoid, sjtu, zju]
status: complete
updated: 2026-12-10
summary: "以物体系关键点标定并组合原子技能，通过闭环全身跟踪扩增示教，再用预测历史块和混合监督训练 KeypointVLA；区分采集器真机与视觉策略零样本部署。"
original:
  - ../../sources/papers/huscale_arxiv_2611_36260.md
sources:
  - ../../sources/papers/huscale_arxiv_2611_36260.md
  - ../../sources/repos/guanyucai-sjtu-huscale.md
related:
  - ../tasks/loco-manipulation.md
  - ../methods/vla.md
  - ../methods/whole-body-motion-tracking.md
---

# HuScale：用 KeypointVLA 扩展人形移动操作任务数据｜HuScale: Scalable Task-Level Data Generation for Humanoid Loco-Manipulation with KeypointVLA

## 一句话定义

先校准可复用的原子技能，让机器人在随机场景中执行并筛出成功示教，再训练能通过同一关键点接口执行长程任务的视觉语言动作策略。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| VLA | Vision–Language–Action | 从相机、语言和状态预测动作块 |
| IK | Inverse Kinematics | 根据物体相对目标和实测身体状态生成参考 |
| RTC | Real-Time Chunking | 固定尚在执行的前缀，减少新旧动作块跳变 |
| PD | Proportional–Derivative Control | 同步执行腕指关节目标 |

## 为什么重要

| 项 | 内容 |
|---|---|
| 机构 | 上海交通大学、浙江大学 |
| 预印本 | 2026-11-26，arXiv v1 |
| 任务 | 六项仿真任务及三项 Unitree G1 实机任务 |

采集器可重用技能，但训练策略需要学会从视觉发出新的关键点目标。这给[移动操作](../tasks/loco-manipulation.md)提供了另一种数据入口：复用校准与验收规则，而不是为每个场景重新遥操。跟踪能力与任务策略仍分开，后者并不直接预测电机力矩。

## 核心机制

1. **标定与编译。** 人或 GPT6 Astra 用同一 Viser 工具编辑物体坐标系下的目标、阶段、姿态及验收条件。任务编译器检查技能前置条件，跟随场景中物体布局转换目标到世界系。移动使用 A* 路线与预训练 SONIC 先验，交互使用在线全身 IK；两路共用时间线和手部命令。
2. **采集标签。** [全身运动跟踪](../methods/whole-body-motion-tracking.md)执行参考，实测状态反馈给参考生成器；仿真部分阶段可触发重算。只保留同时达成终点和前序持续条件的轨迹。记录的训练动作是命令目标，不是最终实际执行位姿；后者另作辅助记录。
3. **策略与跟踪接口。** [VLA](../methods/vla.md)每 0.3 秒预测 45 个 20 ms 的目标，每个 62 维：骨盆、头、双手、双脚六点的位置和四元数，共 42 维，另有 6 维腕关节和 14 维手指目标。低层跟踪独立训练后冻结，腕指用 PD；动作块以预测时刻的相机地面投影/水平朝向为参考。
4. **处理块间误差。** 注入网络对上一个动作块的预测并转到当前参考系。训练用 15 点固定前缀、15 点逐渐混入真值、15 点真值；固定前缀无直接损失，却为后续导数监督供给边界条件。位置和关节可线性混合，旋转在 SO(3) 上插值。

```mermaid
flowchart LR
  A["物体系技能标定"] --> B["编译任务与随机化场景"]
  B --> C["导航参考及交互 IK"]
  C --> D["跟踪执行与物理验收"]
  D -->|实测状态| C
  D -->|成功示教| E["同步图像和命令关键点"]
  E --> F["训练 KeypointVLA"]
  F --> G["发出关键点块和腕指目标"]
  G --> H["冻结跟踪器及腕指 PD"]
  H -->|新图像及状态| G
```

## 源码运行时序图

这张图只对应公开的 MuJoCo **采集**路径，不代替尚未发布的 KeypointVLA 训练及真机流程。

```mermaid
sequenceDiagram
  autonumber
  participant U as collect.py
  participant B as collect_g1_interactive_task_rollouts_v2.py
  participant V as validate_g1_lowlevel_receding_v2_deployment.py
  participant W as 单次 v2 rollout shell
  participant R as run_g1_interactive_task_rollout.sh
  U->>B: 按任务配置启动采集模块
  B->>V: 检查 checkpoint、ABI 和形状
  V-->>B: 返回校验摘要
  B->>B: 将预校验信息传给 worker 进程
  loop 各次物理 rollout
    B->>W: 调用 v2 单次 rollout
    W->>R: 设置低层执行配置并交给基础入口
    R-->>B: 回传采集进程结果
  end
```

## 评测与对比

- **数据吞吐（§4.2）：** 单卡 RTX 4090（作者注明 48 GB）最高每实时时钟小时 683 条轨迹、8.62 小时轨迹时长。这是仿真采集吞吐，不含从零训练策略，也不是 8.62 小时实机采集。六任务各 2,000 条入选示教，视觉重渲染不另计回合。
- **仿真学习（§4.1、§4.3）：** 三种 VLM 骨干各自训练动作头；六任务各 30 个留出场景，每场景三种机器人起点。§4.4 的前块注入对比另外在 50 个仿真场景跑执行，GT-only 的 7.64 cm 均值剔除了十个超范围样本，需和分布一起读。
- **真机（表 3）：** 改装 ZED 2i 的 G1，视觉策略使用左右 RGB 而非深度图。箱放置、床头柜、踏板投放的采集器成绩分别是 9/10、7/10、5/10；仅用仿真示教和重渲染训练的闭环策略分别是 8/10、7/10、4/10，两种实验不合并。

## 工程实践

先核对六种任务配方、可用低层跟踪权重及 MuJoCo 采集入口，再决定复现范围。官方仓库公开这一支路，但还未开放完整数据、KeypointVLA 架构及训练、跟踪器训练、Astra 标定自动化和真机部署。根目录标注 CC BY-NC 4.0；第三方来源需单独核对。本文没有实际运行仿真或实机。

## 局限与风险

免逐轨迹人工编辑并不等于从零免人工：任务配方仍依赖可用技能标定、对象和场景配置。真机每项仅十次，长程视觉误差会积累，持续蹲姿或单脚支撑有执行器过热和低层震荡风险。

## 结论

HuScale 的价值在于把少量对象相对标定放大成可通过物理验收的闭环示教；已公开的采集与论文中验证的端到端训练不是同一交付范围。

- 查采集产能时分开报告技能标定、并行 rollout、接受率和任务训练成本。
- 对比动作策略时分开计入历史块衔接、低层跟踪和接触成败。
- 真机选型分别验收已知物体位姿的采集器与从视觉闭环执行的策略。

## 关联页面

- [移动操作纵深](../../roadmap/depth-loco-manipulation.md)

- [移动操作](../tasks/loco-manipulation.md)
- [视觉语言动作模型](../methods/vla.md)
- [全身运动跟踪](../methods/whole-body-motion-tracking.md)

## 参考来源

- [论文通读归档](../../sources/papers/huscale_arxiv_2611_36260.md)
- [官方源码和发布边界](../../sources/repos/guanyucai-sjtu-huscale.md)

## 推荐继续阅读

- [HuScale 项目及真机演示](https://guanyucai-sjtu.github.io/huscale-project-page/)
