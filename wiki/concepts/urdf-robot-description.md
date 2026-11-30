---
type: concept
tags: [robotics, urdf, kinematics, dynamics, modeling, ros]
status: complete
updated: 2026-11-28
related:
  - ../entities/freecad.md
  - ../entities/pinocchio.md
  - ../entities/dynibo.md
  - ../entities/mujoco.md
  - ../formalizations/articulated-body-algorithms.md
  - ./floating-base-dynamics.md
  - ./robot-link-and-rotor-inertia.md
  - ../entities/urdf-studio.md
  - ../entities/quadruped-control-curriculum.md
  - ../entities/robot-descriptions-py.md
  - ../entities/awesome-robot-descriptions.md
  - ../entities/fiveages-sim-robot-descriptions.md
  - ../entities/urdf-files-dataset.md
  - ../queries/urdf-link-inertia-real-robot-check.md
  - ../queries/wheeled-dual-arm-humanoid-urdf-workflow.md
  - ../entities/paper-apollo-blender.md
  - ../comparisons/robot-description-catalogs.md
sources:
  - ../../sources/courses/quadruped_control_simulation_rl_curriculum.md
  - ../../sources/repos/dynibo.md
  - ../../sources/repos/robot-descriptions-py.md
  - ../../sources/repos/urdf_files_dataset.md
  - ../../sources/papers/urdf_link_inertia_real_robot_check.md
  - ../../sources/blogs/zane-hub-wheeled-dual-arm-urdf-workflow-2026-11-14.md
original:
  - ../../sources/blogs/zane-hub-wheeled-dual-arm-urdf-workflow-2026-11-14.md
summary: "URDF 是 ROS 生态统一的机器人连杆-关节-惯量描述格式；四足课程从 17-link 树解析入手，理解 n_q 与 n_v 差异是动力学编程的前提。"
---

# URDF（统一机器人描述格式）

**URDF（Unified Robot Description Format）** 是用 XML 描述机器人 **连杆几何、关节类型、惯量与碰撞体** 的标准格式，是 ROS、MuJoCo、Pinocchio 等栈的 **共同建模入口**。

## 一句话定义

> 一份 XML 把「机器人长什么样、关节怎么连、质量惯量多少」说清楚，供仿真、控制和可视化共用。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| URDF | Unified Robot Description Format | 统一机器人描述格式 |
| MJCF | MuJoCo XML Format | MuJoCo 原生模型格式，常与 URDF 互转 |
| SDF | Simulation Description Format | Gazebo 等使用的仿真描述格式 |
| FK | Forward Kinematics | 由关节角求连杆位姿 |
| CoM | Center of Mass | 质心，`<inertial>` 标签核心量 |
| ROS | Robot Operating System | URDF 最常随 ROS 包分发 |
| SDK | Software Development Kit | 实机厂商常提供 URDF + SDK 联调 |

## 为什么重要

四足课程 Ch2 从 **17 个 link 的运动学树** 出发：不懂 URDF，就无法理解为何四足浮动基有 **$n_q=19$（含四元数姿态）而 $n_v=18$（角速度 3 维）**，也无法正确调用 ABA/RNEA。

## 核心原理与结构

| 元素 | 含义 |
|------|------|
| `<link>` | 刚体：visual / collision / inertial |
| `<joint>` | 连接两 link：revolute、fixed、continuous 等 |
| `<inertial>` | 质量、质心、惯性张量 |
| 运动学树 | 单父节点树；四足通常 12 驱动关节 + 浮动基 |

### 四足典型参数规模

课程 Ch3 强调：一条四足 URDF 可有 **~200+ 标量参数**（几何、惯量、关节限位、摩擦等），其中大量 **不可辨识或弱可观**，SysID 需筛选。

## 工程实践：从描述到部署

1. 厂商提供 URDF（如 Unitree / Zsibot）
2. 导入 [Pinocchio](../entities/pinocchio.md) / [Dynibo](../entities/dynibo.md) / MuJoCo / MATRiX（Dynibo 仅树状 revolute/continuous/prismatic/fixed）
3. 核对惯量、关节轴向与实机一致（分层抽检见 [URDF 连杆惯量对照真机检查](../queries/urdf-link-inertia-real-robot-check.md)）
4. SysID 修正关键参数（摩擦、转子惯量）

工具：[FreeCAD](../entities/freecad.md)（参数化 CAD 与 STEP 导出）、[URDF Studio](../entities/urdf-studio.md)、[step2urdf](../entities/step2urdf.md)。现成开源描述的选型见 [机器人描述目录选型](../comparisons/robot-description-catalogs.md)：Python 实验用 [robot_descriptions.py](../entities/robot-descriptions-py.md)，ROS 2 / 国内新机用 [fiveages-sim](../entities/fiveages-sim-robot-descriptions.md)，parser 回归用冻结的 [URDF Files Dataset](../entities/urdf-files-dataset.md)。


**轮式双臂人形的从零建模**：按 CAD 零位冻结、单树拓扑、xacro、惯量、mesh、校验和控制/跨仿真器转换七步推进，见[轮式双臂人形 URDF 建模与工具链](../queries/wheeled-dual-arm-humanoid-urdf-workflow.md)。特别注意惯性坐标系支持 rpy、CAD 惯量单位换算和 ROS 2 mimic 接口的发行版差异。

```mermaid
flowchart LR
    CAD["CAD 模型与厂商参数 (质量 / 质心 / 惯量 / 几何)"] --> XML["URDF XML 单父节点运动学树 (link + joint + inertial)"]
    XML --> Engine["导入仿真与动力学内核 (Pinocchio / Dynibo / MuJoCo / Isaac)"]
    Engine --> Check["核对 n_q 与 n_v 维数、关节轴向与惯量一致性"]
    Check --> SysID["SysID 实机辨识修正 (补齐摩擦、转子惯量等 URDF 缺失项)"]
```

## 局限与常见误区

- **误区：「URDF 够准就能 Sim2Zero」。** 执行器动力学、间隙、柔性不在 URDF 标准字段里。
- **误区：「四元数姿态占 4 维所以 $n_q=n_v$」。** 姿态用四元数存储但速度在切空间，维数不同。

## 关联页面

- [机器人本体（Embodiment）](./embodiment.md) — URDF 描述身体结构；策略部署还需核对观测、动作与控制契约
- [Articulated Body Algorithms](../formalizations/articulated-body-algorithms.md)
- [Pinocchio](../entities/pinocchio.md) — C++ 刚体动力学全家桶
- [Dynibo](../entities/dynibo.md) — Rust 运行时 URDF → FK/RNEA 轻量内核
- [Floating Base Dynamics](./floating-base-dynamics.md)
- [System Identification](./system-identification.md)
- [Quadruped Control Curriculum](../entities/quadruped-control-curriculum.md)
- [仿真物理保真度链路](../queries/simulation-physics-fidelity.md) — URDF 属第 ① 几何/惯量层，误差被上层逐级放大
- [Physics Fidelity ↔ Sim2Real Gap](./physics-fidelity-sim2real-gap.md) — 几何/惯量标定误差如何转化为姿态漂移
- [机器人描述目录选型](../comparisons/robot-description-catalogs.md)
- [robot_descriptions.py](../entities/robot-descriptions-py.md)
- [URDF Files Dataset](../entities/urdf-files-dataset.md) — 322 Bundle 上的 xacro / 解析失败 / 跨源重复统计
- [APOLLO Blender](../entities/paper-apollo-blender.md) — URDF/URDD 进 Blender 出论文图，不是仿真导入
- [轮式双臂人形 URDF 建模与工具链](../queries/wheeled-dual-arm-humanoid-urdf-workflow.md) — 从 CAD 零位到 ROS 2 和多仿真器交付的七步流程
- [URDF 连杆惯量对照真机检查](../queries/urdf-link-inertia-real-robot-check.md) — `<inertial>` 与台秤 / $g(q)$ / 辨识回归的对照清单
- [URDF2Ontology（arXiv:2611.13850）](../entities/paper-urdf2ontology.md) — 把 URDF 运动学图转成可推理的 OWL 语义本体，补充几何/动力学模型不直接表达的能力关系
- [URDF vs MJCF vs SDF vs OpenUSD](../comparisons/urdf-vs-mjcf-vs-sdf-vs-openusd.md) · [MJCF（MuJoCo XML 模型格式）](./mjcf.md) — 四大机器人描述格式横向选型及 MuJoCo 原生格式专页
- [机器人数字孪生](./digital-twin.md) · [机器人建模与数字孪生纵深路线](../../roadmap/depth-robot-modeling-digital-twin.md) — 从 CAD 准备到 URDF/MJCF/USD 与 SIL/HIL 孪生闭环的完整路径

## 推荐继续阅读

- ROS 文档：[URDF Tutorials](http://wiki.ros.org/urdf/Tutorials)
- [Pinocchio Quick Start](../queries/pinocchio-quick-start.md)

## 参考来源

- [sources/courses/quadruped_control_simulation_rl_curriculum.md](../../sources/courses/quadruped_control_simulation_rl_curriculum.md) — 课程 Ch2–Ch3 URDF 与参数评估
- [sources/repos/dynibo.md](../../sources/repos/dynibo.md) — 运行时树状 URDF → 运动学/动力学库入口对照
- [sources/repos/robot-descriptions-py.md](../../sources/repos/robot-descriptions-py.md) — Python 统一加载 190+ URDF/MJCF
- [sources/repos/urdf_files_dataset.md](../../sources/repos/urdf_files_dataset.md) — RA-L 2024 URDF 语料与解析分析
- [sources/papers/urdf_link_inertia_real_robot_check.md](../../sources/papers/urdf_link_inertia_real_robot_check.md) — `<inertial>` 规范、CAD 符号与真机对照一手索引

- [Zane Hub：轮式双臂人形 URDF 工程工作流](../../sources/blogs/zane-hub-wheeled-dual-arm-urdf-workflow-2026-11-14.md) — 用户提供 PDF，2026-11-14；建模及转换验收
