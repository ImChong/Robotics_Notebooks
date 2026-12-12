---
type: entity
tags: [paper, loco-manipulation, humanoid, whole-body-control, mujoco, scu, meituan]
status: complete
updated: 2026-12-12
project_id: sparsetobody
arxiv: "2612.09664"
project: https://chongyang-99.github.io/SparseToBody/
summary: "SParseToBody 用稀疏关键点及五指命令让多模态智能体生成移动操作计划，经跨形态编译、冻结 WBC 和 MuJoCo 验证修复；报告 52 个单机仿真组合与一个 12 机并行场景。"
related:
  - ../tasks/loco-manipulation.md
  - ../methods/whole-body-motion-tracking.md
  - ../methods/robot-agent-harness.md
sources:
  - ../../sources/papers/health-rank500-368-sparsetobody.md
  - ../../sources/papers/sparsetobody-arxiv-2612-09664.md
  - ../../sources/repos/sparsetobody-live-studio.md

original: ../../sources/papers/health-rank500-368-sparsetobody.md
---

# SParseToBody：用智能体与稀疏全身控制自动生成移动操作 / SParseToBody: Automated Loco-Manipulation Generation via Agentic Sparse Whole-Body Control

## 一句话定义

让智能体编写稀疏的身体姿势和抓握计划，由冻结控制器维持双足平衡，再用仿真日志检查接触和任务完成并迭代修复。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| WBC | Whole-Body Control | 固定频率执行全身跟踪与稳定控制 |
| FK | Forward Kinematics | 从静态机器人形态计算身体及末端几何 |
| IK | Inverse Kinematics | 从末端目标解关节状态；此方法不在手臂和腿上叠加 IK 覆写 |
| DSL | Domain-Specific Language | 编写关键点、五指和接触条件的专用语言 |
| ILC | Iterative Learning Control | 根据仿真误差，修正下一次仿真的参考轨迹 |

## 核心信息

| 字段 | 内容 |
|---|---|
| 机构 | 四川大学（SCU）、美团（Meituan LongCat） |
| 作者 | Chongyang Xu、Zipeng Ye、Yuchen Xie、Ziliang Feng |
| 原文 | [arXiv:2612.09664v1](https://arxiv.org/abs/2612.09664v1) |
| 实验环境 | MuJoCo 4.0；Unitree G1/H2、RoboParty RP1、AgiBot A3 Ultra 的仿真模型 |

## 为什么重要

同一个动作目标应如何迁移到不同腰部结构、臂长和手型的机器人，是[移动操作](../tasks/loco-manipulation.md)的难点。用可编辑的稀疏目标做中间层，让上层专注任务几何，下层专注[全身运动跟踪](../methods/whole-body-motion-tracking.md)。

## 核心原理

- **接口**：双腕、双踝、骨盆都是位姿目标，躯干独立给朝向；手指协同命令另行表示。不用末端 IK 覆写或粘性焊接来替代仿真接触。
- **编译**：智能体在物体坐标中编写 PlanSpec；按机器人静止 FK 修正末端偏移、可达范围、姿态与跨障净空。平移与旋转使用连续到二阶的曲线，再交给各形态的冻结 50 Hz 控制策略。
- **修复**：物理日志违反断言时，连续局部误差交给有界 PD-ILC；需要改阶段或轨迹结构时由外层智能体更新计划。验收从初始条件重放，避免用中间补丁充当整条任务成功。

## 流程总览

```mermaid
flowchart LR
    Scene["场景几何与任务目标"] --> Planner["智能体：PlanSpec 与物理断言"]
    Planner --> Compile["跨形态 FK 修正及连续曲线编译"]
    Compile --> Sim["冻结 WBC 与 MuJoCo 接触仿真"]
    Sim --> Check{"完整重放满足断言？"}
    Check -->|满足| Verified["记录通过的轨迹"]
    Check -->|局部连续误差| Repair["内层参考修正"]
    Repair --> Sim
    Check -->|计划级问题| Planner
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant Studio as studio/app.js
    participant Ws as LiveWBCServer
    participant Robot as LiveRobotInstance
    participant Driver as Sparse5Controller
    participant Sim as MuJoCo
    Studio->>Ws: WebSocket 发送目标与显示模式
    Ws->>Ws: ws_handler 处理命令
    Ws->>Robot: sim_loop 调用 step_once
    Robot->>Driver: compute_action 从观察与关键点窗求关节目标
    Driver->>Driver: ONNX Runtime 推理
    Robot->>Driver: apply_pd_step
    Driver->>Sim: 推进 10 个物理子步
    Robot-->>Ws: 返回姿态及跟踪遥测
    Ws-->>Studio: 二进制广播帧
```

此图只覆盖公开的 Live Studio 演示代码：控制名义频率 50 Hz，网页后端每两步广播一次。论文的 PlanSpec 编译、两层修复和正式检查点没有随这段演示代码公开，不能将图写成完整 Harness 源码时序。[版本及范围](../../sources/repos/sparsetobody-live-studio.md)。

## 工程实践

比较这类[机器人智能体执行框架](../methods/robot-agent-harness.md)时，把输入关键点约定、控制频率、物理子步和网络广播频率分别记下来；同时保存初始状态、物理参数与验收断言。浏览器回放适合看可视结果，不能替代独立执行或成功率复测。

## 实验与评测

- 表 III 的 **52/52** 是 13 个既定单机技能 × 4 种仿真机型：关键点控制 4/4、移动操作 32/32、灵巧任务 16/16。不是 52 次随机留出试验。
- 22 项展示涵盖六级能力。12 台机器人在一个 **32.4 秒**的编排场景中并行且未跌倒；没有证明任意队伍规模或任意场景下均能成功。
- 文章第 V 节的视觉策略蒸馏、随机布局泛化和真机迁移是下一阶段假设，不能与本版仿真结果混排。

## 对比与局限

与固定底座末端执行不同，这里让冻结策略协调身体，仿真借助形态轮廓和场景几何。没有真机验证；官方网页、回放资产及部分演示后端可见，但 Agent harness 与依赖的策略/机器人资产没有确认公众可完整取得，所以保留草稿。

## 结论

研究演示说明，稀疏接口可把多种人形机型接到相同的任务规划层，但可用性取决于低层控制器的可执行范围。

- 将冻结控制器的已有跟踪能力与上层规划可复用性分别评价。
- 把 52 个仿真组合与真实设备统计分开；记录重试策略和失败案例。
- 浏览器回放和可见的后端源码不能作为完整训练或部署的复现凭据。

## 一手资料复核

作者以 SparseToBody 命名，图1中的被冻结 50 Hz 控制器按稀疏关键点与手指协同控制各角色；仿真使用刚体接触与固定库仑摩擦。

不将无需臂IK或粘性抓取的仿真构造外推到未实测的环境。

## 参考来源

- [一手资料与原文核对](../../sources/papers/health-rank500-368-sparsetobody.md)

- [全文及作者归档](../../sources/papers/sparsetobody-arxiv-2612-09664.md)
- [官方演示运行源码与发布边界](../../sources/repos/sparsetobody-live-studio.md)

## 关联页面

- [移动操作](../tasks/loco-manipulation.md)
- [全身运动跟踪](../methods/whole-body-motion-tracking.md)
- [机器人智能体执行框架](../methods/robot-agent-harness.md)

## 推荐继续阅读

- [作者项目主页与交互演示](https://chongyang-99.github.io/SparseToBody/)
