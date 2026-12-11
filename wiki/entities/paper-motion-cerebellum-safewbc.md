---
type: entity
tags: [paper, motion-cerebellum-survey, humanoid, motion-control, snu]
status: complete
updated: 2026-12-10
arxiv: "2605.25546"
venue: "arXiv:2605.25546 / curated"
summary: "安全：控制屏障函数接到全身控制后面。输入是全身控制命令、状态约束和扰动裕度；实现上用输入到状态安全控制屏障函数修正控制量，使关节限位、自碰撞、障碍距离等约束保持安全；重点是把安全层接到 WBC/策略输出后面。"
original: ../../sources/papers/motion_cerebellum_survey_36_safewbc.md
sources:
  - ../../sources/papers/motion_cerebellum_survey_36_safewbc.md
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_motion_cerebellum_survey.md
  - ../../sources/papers/motion_cerebellum_64_catalog.md
related:
  - ../overview/humanoid-motion-cerebellum-technology-map.md
  - ../overview/motion-cerebellum-category-04-wbt-base.md
---

# SafeWBC

**SafeWBC** 收录于 [具身智能研究室 · 运动小脑 64 篇长文](https://mp.weixin.qq.com/s/Kx9myecE1Z0eGqOapoqQnA) **第 36/64** 篇，归类为 **D 全身跟踪基座**。

## 一句话定义

安全：控制屏障函数接到全身控制后面。输入是全身控制命令、状态约束和扰动裕度；实现上用输入到状态安全控制屏障函数修正控制量，使关节限位、自碰撞、障碍距离等约束保持安全；重点是把安全层接到 WBC/策略输出后面。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制层 |
| RL | Reinforcement Learning | 通过与环境交互学习策略的范式 |
| Loco-Manip | Loco-Manipulation | 行走与操作动力学耦合的全身任务 |

## 为什么重要

- 安全：控制屏障函数接到全身控制后面。输入是全身控制命令、状态约束和扰动裕度；实现上用输入到状态安全控制屏障函数修正控制量，使关节限位、自碰撞、障碍距离等约束保持安全；重点是把安全层接到 WBC/策略输出后面。
- 运动小脑 64 篇 **#36/64** · 安全：控制屏障函数接到全身控制后面。

## 核心机制（归纳）

### 1）策展导读要点

安全：控制屏障函数接到全身控制后面。输入是全身控制命令、状态约束和扰动裕度；实现上用输入到状态安全控制屏障函数修正控制量，使关节限位、自碰撞、障碍距离等约束保持安全；重点是把安全层接到 WBC/策略输出后面。

### 2）策展导读要点

机构：首尔大学 朴在亨课题组（待最终核对）

### 方法流程图

```mermaid
flowchart LR
    A["KinWBC 生成优先序运动学参考"] --> C["ISSf-CBF 速度安全过滤器"]
    B["状态约束与扰动裕度 (关节限位/自碰撞/障碍距离)"] --> C
    C -->|"最小修正参考"| D["DynWBC 动力学追踪 (qpOASES)"]
    D --> E["满足安全与接触约束的控制输出"]
```

## 工程实践

- **三层安全传递链路（arXiv:2605.25546v1 / DYROS safeWBC）**：`KinWBC` 生成优先序运动学参考 → `ISSf-CBF` 速度安全过滤器在有界扰动裕度下最小修正参考（覆盖关节限位、自碰撞与双臂工作空间）→ `DynWBC`（`qpOASES`）追踪修正参考并强制全身动力学与接触稳定性约束。
- **运动学至动力学安全边距标定**：对 ISSf-CBF 参数保守调定以吸收底层追踪误差与模型失配。

### 源码运行时序图

官方仓库 `dyroshumanoid/safeWBC` 提供可运行节点与启动入口，主入口为 `dyros_tocabi_v2/tocabi_moveit_config/launch/demo.launch`、核心实现 `dyros_tocabi_v2/tocabi_moveit_config/launch/demo_gazebo.launch` 与 `dyros_tocabi_v2/tocabi_moveit_config/launch/run_benchmark_ompl.launch`（检出函数/符号 `drop, loadmodel`）。

```mermaid
sequenceDiagram
    autonumber
    participant L as dyros_tocabi_v2/tocabi_moveit_config/launch/demo
    participant N1 as dyros_tocabi_v2/tocabi_moveit_config/launch/demo
    participant N2 as dyros_tocabi_v2/tocabi_moveit_config/launch/run_
    participant OUT as tf2_ros/static_transform_publisher
    L->>N1: Load params and start node tf2_ros/static_transform_publisher
    N1->>N2: Publish sensor stream and state via drop
    N2->>OUT: Run online estimation / optimization and update map or control
    OUT-->>N1: Feedback refined state / visualization topic
```

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 36/64 |
| 分组 | D 全身跟踪基座 |
| 机构 | 首尔大学 朴在亨课题组（待最终核对） |
| 论文/项目 | https://kwlee365.github.io/SafeWBC-Website/ |

## 结论

**SafeWBC 把安全做成挂在 WBC/策略输出之后的一层「控制量修正器」，而不是重新训练一个更安全的策略——好处是与上游控制器解耦，代价是它只能改动作、改不了意图。**

- 真正起作用的是 **输入到状态安全控制屏障函数** 对控制量的在线修正：关节限位、自碰撞、障碍距离被统一写成状态约束，并显式留出扰动裕度。
- 接口位置是这条工作的核心取舍：安全层接在全身控制命令之后，因此对上游是模型法 WBC 还是 RL 策略都不敏感，可作为既有栈的加装件。
- 适用边界：本条目属运动小脑的 **身体层**（D 全身跟踪基座），只保障控制量层面的约束满足，不承担 VLA/世界模型那一层的任务规划与语义安全。
- 本页是 64 篇 survey 的策展编译（#36/64），机构信息（首尔大学 朴在亨课题组）自标为待最终核对；量化 benchmark 与实机指标请回到项目页与原文，不要拿本页当性能依据。

## 实验与评测

- 本页在公众号/survey **策展编译**基础上补充机制归纳；**量化 benchmark、消融与实机指标以原文 PDF / 项目页为准**（链接见 [参考来源](#参考来源)）。
- 与同栈姊妹篇对照时，请回到对应 **技术地图 / 42 篇栈 / BFM 地图 / VLN 地图** 总览中的实验段落。

## 与其他工作对比

| 工作 | 所属组别与定位 | 安全介入层与机制 | 触发与代价权衡 |
|---|---|---|---|
| **SafeWBC（本文，arXiv:2605.25546v1）** | [D 全身跟踪基座](../overview/motion-cerebellum-category-04-wbt-base.md) #36/64 | `KinWBC` 与 `DynWBC`（`qpOASES`）之间接入 **ISSf-CBF 速度安全过滤器** | 在有界扰动裕度下最小修正速度参考，统一约束关节限位、自碰撞与双臂工作空间；对上游控制器解耦，但仅修正动作量不改变任务意图 |
| **[ConstrainedMimic](./paper-motion-cerebellum-constrainedmimic.md)** | D 全身跟踪基座 #35/64 | 在 motion tracking 策略动作外叠加实时约束投影/安全过滤 | 保留跟踪策略动作表现同时守住关节/接触/碰撞边界，侧重 RL 运动跟踪输出投影 |
| **[SafeFall](./paper-hrl-stack-41-safefall.md)** | D 全身跟踪基座 #37/64（`arXiv:2511.18509`） | 轻量 GRU 跌倒预测器 + 旁路保护策略（正常时休眠） | 不阻止正常步态越界，而是在跌倒不可避免时主动放弃原轨迹以降低接触力与关节冲击 |

> 注：SafeWBC 实体页在策展编译与 TOCABI 三层链路上归纳机制，不把不同硬件平台（TOCABI vs G1）的数值直接横向对比；完整消融与实机指标以原论文与项目页为准。

## 常见误区或局限

1. 运动小脑条目解决 **身体层** 问题，不替代 VLA/世界模型的任务规划。

## 关联页面

- 技术地图：[humanoid-motion-cerebellum-technology-map.md](../overview/humanoid-motion-cerebellum-technology-map.md)
- 分类 hub：[motion-cerebellum-category-04-wbt-base.md](../overview/motion-cerebellum-category-04-wbt-base.md)
- [Whole-Body Motion Tracking · 人形全身动作跟踪](../methods/whole-body-motion-tracking.md)：SafeWBC 归属人形全身跟踪基座路线，用于在全身控制命令执行阶段守住关节限位、自碰撞与工作空间安全边界。
- [Robot Control System Architecture · 机器人控制系统架构](../methods/robot-control-architecture.md)：SafeWBC 在 KinWBC 运动学参考与 DynWBC 动力学追踪之间接入 ISSf-CBF 速度安全过滤器，形成解耦的分层控制架构。

## 参考来源

- [motion_cerebellum_survey_36_safewbc.md](../../sources/papers/motion_cerebellum_survey_36_safewbc.md)
- [motion_cerebellum_64_catalog.md](../../sources/papers/motion_cerebellum_64_catalog.md)
- [wechat_embodied_ai_lab_humanoid_motion_cerebellum_survey.md](../../sources/blogs/wechat_embodied_ai_lab_humanoid_motion_cerebellum_survey.md)

## 推荐继续阅读

- [运动小脑技术地图](../overview/humanoid-motion-cerebellum-technology-map.md)
- [人形 RL 身体系统栈](../overview/humanoid-rl-motion-control-body-system-stack.md)
