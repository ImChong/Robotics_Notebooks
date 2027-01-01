---
type: method
tags: [navigation, robotics, planning]
status: complete
updated: 2027-01-01
summary: "将目标、环境感知、路径规划和运动控制连接为可验证的机器人导航流程。"
sources:
  - ../../sources/sites/methods-primary-robot-navigation-workflow-2026-11-26.md
original:
  - ../../sources/sites/methods-primary-robot-navigation-workflow-2026-11-26.md
related:
  - ../entities/paper-easynav.md
  - ../entities/rt-agv.md
  - ../entities/paper-iplanner.md
  - ../entities/article-nvidia-microduck-obstacle-avoidance.md
  - ../entities/xvinavbench.md
  - ../entities/paper-openxnav.md
  - ../entities/robocon-legged-map.md
  - ../concepts/hierarchical-quadruped-navigation-stack.md
  - robot-state-estimation-workflow.md
  - ../overview/navigation-slam-autonomy-stack.md
---

# Robot Navigation Workflow · 机器人导航与路径执行

## 一句话定义

将目标、环境感知、路径规划和运动控制连接为可验证的机器人导航流程。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| BT | Behavior Tree | 编排计划、控制、重试与恢复行为 |
| SLAM | Simultaneous Localization and Mapping | 在未知环境联合估计位置与地图 |
| TF | Transform | ROS 的时序坐标变换接口 |

## 为什么重要

全局可达不代表当前能安全通过。把定位、路径、局部控制和行为恢复分开，可区分地图认错、规划不可行、跟踪失败和恢复策略问题。

## 主要技术路线（核心机制）

1. Nav2 将行为编排与规划、控制、恢复服务解耦。代价地图把占用、未知和障碍膨胀编码进二维网格；感知层可融合激光、深度等障碍来源。全局规划搜索可行路线，控制器读取路线与局部环境并输出控制量。
2. [A*](a-star.md) 与 [动态窗口法](dwa.md) 分别是全局搜索与局部控制的例子，不是 Nav2 的唯一或固定组合。状态估计需提供一致的 `map → odom → base_link`，局部控制应避免直接承受全局重定位跳变。

### 流程总览

```mermaid
flowchart LR
  goal["目标与行为编排"]
  plan["规划器与全局路径"]
  ctl["局部控制器"]
  base["机器人底层"]
  obs["传感器与位姿估计"]
  cost["代价地图"]
  rec["受限恢复或停止"]
  goal --> plan --> ctl --> base --> obs
  obs --> cost --> plan
  cost --> ctl
  ctl --> rec --> goal
```

## 工程实践

- 先录制定位变换、全局路径、局部代价图和命令速度；控制接入前，用袋回放确认动态障碍和机器人轮廓影响的代价区间。
- 测试堵路、定位跳变、传感器中断和窄通道：记录成功率、碰撞、重规划次数、控制超时和人工接管；区分行为终止与单次计划失败。

## 局限与风险

二维占用与膨胀半径不能刻画台阶、坡面和可跨越体积，不应视为复杂地形上的可通行性证明。规划器输出也不能替代硬件急停与安全层。

## 关联页面

- [EasyNav](../entities/paper-easynav.md)：共享时空状态、感知触发实时循环与异构地图插件；分别测速度发布频率和新控制更新频率，不把反应命令时延当物理制动。

- [RT-AGV](../entities/rt-agv.md)：ROS任务执行与STM32轮速闭环的工程实例。

- [iPlanner](../entities/paper-iplanner.md)：离线可微代价地图监督单帧深度到局部路径，无需在线训练地图。
- [Microduck ToF 避障](../entities/article-nvidia-microduck-obstacle-avoidance.md)：固定行走策略，仅学习速度请求修正；区分手柄导航与自主全局规划。

- [OpenXNav](../entities/paper-openxnav.md)：以源帧位姿、像素反投影和LiDAR占据求交连接慢推理与即时局部规划；物理交互仍需人工辅助。

- [HoloAgent-1：导航、操作与异构多机器人编排](../entities/paper-holoagent-1.md)

- [MatNWM](../entities/paper-matnwm.md)：用两次少步推演的平均代价排序候选路线；画面质量与开环轨迹误差分开验收。
- [EchoNav](../entities/paper-echonav.md)：从短 RGB 历史估计局部占用及可靠性，保留未知区域后交给路径规划器。

- [BSC-Nav](../entities/paper-bsc-nav.md)：地标、认知体素图与工作记忆协作，语义候选之后独立走路径规划与定位。

- [DejaVenu：变化环境中的无度量空间记忆](../entities/paper-dejavenu.md)：把多次巡访的 RGB 观测积累成语义地点图，以地点和时间查询物体状态，并为局部导航策略挑选视觉子目标。
- [InJePA](../entities/paper-injepa.md)：图像目标下先提局部潜态，再用动作预测结果更新后续候选。

- [RoboLINE](../entities/paper-roboline.md)：把朝向当前说话者的时机从目标导航中拆开，并用人类第一视角音视频学习；导航评测不等同真机部署。

- [ROBOCON-Legged-Map](../entities/robocon-legged-map.md)：从激光与 IMU 位姿守卫，到自主四足搬运、路径重规划和仿真计分的开源可读案例。

- [Nav4Manip](../entities/paper-nav4manip.md)：用下游操作反馈细化接近姿态，避免将进入目标区域等同于末端可操作。

- [四足分层导航](../concepts/hierarchical-quadruped-navigation-stack.md)
- [机器人状态估计](robot-state-estimation-workflow.md)
- [导航与 SLAM 技术栈](../overview/navigation-slam-autonomy-stack.md)

- [Go2 导盲语音解释](../entities/paper-navigation-explainability-assistive-robots.md)：从障碍物和 Nav2 前瞻路点生成语音；把播报与实际执行的一致性同路径跟随分开验证。

## 参考来源

- [方法一手资料与核对范围](../../sources/sites/methods-primary-robot-navigation-workflow-2026-11-26.md)

## 推荐继续阅读

- [Nav2 Navigation Concepts](https://docs.nav2.org/rolling/getting_started/navigation_concepts/)
- [Nav2 Environmental Representation](https://docs.nav2.org/rolling/getting_started/navigation_concepts/environmental_representation/)
- [ROS REP-105](https://www.ros.org/reps/rep-0105.html)

- [XVINavBench](../entities/xvinavbench.md)：固定人形底层运控与RGB观测的真实扫描仿真导航，分离高层策略、区域到达、有效STOP与部分进度评分。
