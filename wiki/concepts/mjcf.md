---
type: concept
tags: [mjcf, mujoco, simulation, modeling, xml, robotics]
topic: [simulation]
status: complete
updated: 2026-12-01
original:
  - ../../sources/papers/mujoco_reading_official_docs_computation_overview.md
sources:
  - ../../sources/papers/mujoco_reading_official_docs_computation_overview.md
  - ../../sources/repos/mujoco.md
  - ../../sources/repos/mujoco-menagerie.md
  - ../../sources/repos/robot-descriptions-py.md
related:
  - ../entities/mujoco.md
  - ./solref.md
  - ./urdf-robot-description.md
  - ../comparisons/urdf-vs-mjcf-vs-sdf-vs-openusd.md
  - ./robot-link-and-rotor-inertia.md
  - ./armature-modeling.md
  - ./humanoid-parallel-joint-kinematics.md
  - ../entities/g1-pushrod-ankle-closed-loop-modeling.md
  - ../queries/simulation-physics-fidelity.md
  - ../../roadmap/depth-robot-modeling-digital-twin.md
summary: "MJCF（MuJoCo XML Format）是 MuJoCo 生态原生的模型与物理配置描述格式，采用嵌套 body 运动学树、CSS 式 default 继承及原生闭链/肌腱/软接触/执行器参数化，将运动学几何与高精度动力学求解设置统一在同一份可编译模型定义中。"
---

# MJCF（MuJoCo XML 模型格式）

**MJCF（MuJoCo XML Format）** 是 [MuJoCo](../entities/mujoco.md) 原生的 XML 模型与场景描述语言，也是 MJX、MuJoCo Warp、MuJoCo Playground 与 MuJoCo Menagerie 等生态工具共享的底层资产格式。

## 一句话定义

**MJCF 用嵌套 `<body>` 与按属性继承的 `<default>` 类体系，把刚体惯量、凸碰撞几何、闭链约束、肌腱与执行器/接触求解参数写进同一份面向物理求解器编译的 XML 文件。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| MJCF | MuJoCo XML Format | MuJoCo 原生模型与仿真场景 XML 描述格式 |
| XML | Extensible Markup Language | MJCF 所基于的可扩展文本标记语法 |
| URDF | Unified Robot Description Format | ROS 生态单父节点树描述格式，可由 MuJoCo 导入但语义较窄 |
| CoM | Center of Mass | 刚体质心；MJCF 中惯性坐标默认相对 body 质心 |
| CCD | Convex Collision Detection | 凸碰撞检测；MuJoCo 窄相仅对凸 geom 做碰撞 |
| GJK | Gilbert–Johnson–Keerthi | MuJoCo 原生窄相碰撞检测的核心距离算法之一 |

## 为什么重要

- **专为物理优化与接触控制设计**：相比仅记录运动学结构与几何外观的 [URDF](./urdf-robot-description.md)，MJCF 在模型层直接内建了约束软硬度（`solref` / `solimp`）、转子折算惯量（`armature`）、隐式积分/求解器选项及传感器延迟缓存，决定策略训练与轨迹优化的物理保真度。
- **直接支持闭链、肌腱与可变形体**：通过 `<equality>`（`weld` / `connect` / `joint`）与 `<tendon>` 空间腱，MJCF 能在保持广义坐标树求解效率的同时表达真实并联闭链（见 [人形机器人并联关节解算](./humanoid-parallel-joint-kinematics.md)）；MuJoCo 3.0 起还通过 `flex` 支持真实可变形体。
- **单份模型贯通全生态**：Menagerie 开源机器人模型库、MJX（JAX）、MuJoCo Warp（CUDA）与 `mjSpec` 程序化建模 API 均围绕 MJCF 编译产物 `mjModel` / `mjData` 展开，复用同一份 MJCF 是减少跨平台 benchmark 模型适配偏差的关键。

## 核心原理与机制

依据 [MuJoCo 官方文档 Modeling 章](../../sources/papers/mujoco_reading_official_docs_computation_overview.md)：

1. **嵌套 `<body>` 构造运动学树（区别于 URDF 的 `link` + `joint`）**：MJCF 中父子刚体直接以 XML 嵌套表达；`<joint>` 的作用是在当前 `<body>` 与父体之间**创造自由度**。若 `<body>` 内未声明 `<joint>`，它即与父体焊死；一个 `<body>` 也可同时包含多个 `<joint>`（例如两个滑动副加一个转动副构成平面运动）。
2. **CSS 式的 `<default>` 类继承**：元素创建时从当前激活的默认类拷贝属性；激活优先级遵循「元素自身 `class` > 最近祖先 `<body>` 的 `childclass` > 顶层默认类」。已显式定义的属性在继承链上不能再退回「未定义」态。
3. **执行器 shortcut 统一展开**：XML 中的 `<motor>`、`<position>`、`<velocity>`、`<intvelocity>`、`<cylinder>`、`<muscle>`、`<dcmotor>` 等快捷标签均在解析期展开为同一种通用的 `general` 执行器，并按三层限幅（`ctrlrange`、`forcerange`、关节/腱侧 `actuatorfrcrange`）作用在动力学上。
4. **接触与约束参数化**：单个 `<geom>` 仅支持凸碰撞体（非凸网格默认取凸包，须预先凸分解并并入同一 `<body>`）；两接触体参数不同时，按 `priority` 与 `solmix` 合成 `condim`、`friction`、`solref` / `solimp`，而 `margin` / `gap` 直接相加。
5. **模块复用与扩展**：`<include>` 将被包含文件顶层元素的子元素合并进主文件（支持多个 `worldbody` 自动合并），`<replicate>` 生成阵列结构；全局 `<compiler>` 设置（如 `angle` 默认弧度或改为度）取最后一次定义。

```mermaid
flowchart LR
    XML["MJCF XML 源文件<br/>(嵌套 body · joint · geom · default · actuator)"] --> INC["&lt;include&gt; 合并与<br/>&lt;default&gt; 继承展开"]
    INC --> COMP["MuJoCo 编译器<br/>(四元数归一 · shortcut 展开为 general · 凸包/质量推导)"]
    COMP --> MODEL["mjModel<br/>(常量运动学/惯量/求解参数)"]
    MODEL --> DATA["mjData<br/>(预分配 buffer + arena · qpos / sensordata)"]
    DATA --> STEP["mj_step / MJX / MuJoCo Warp<br/>(广义坐标动力学与凸接触求解)"]
```

## 工程实践

- **优先用四元数 `quat` 表达朝向**：虽然 MJCF 支持 `axisangle`、`euler`、`xyaxes`、`zaxis`，但内部一律转为单位四元数；直接写 `quat` 可避免受全局 `compiler/eulerseq` 影响。
- **非凸网格务必先凸分解**：MuJoCo 不会对非凸 STL/OBJ 做静默凹面碰撞，而是直接包成凸包，会导致夹爪内腔或凹槽消失；应拆成多个凸 `<geom>` 挂在同一 `<body>` 下，并用 `contype` / `conaffinity` 位掩码过滤自碰撞。
- **分清连杆惯量与转子 `armature`**：高减速比关节的电机折算惯量应写入 `<joint armature="..."/>` 而非叠加到 `<body>` 质量，避免污染重力项并改善数值条件数（参见 [Armature 建模](./armature-modeling.md)）。
- **URDF 转 MJCF 后的校验习惯**：MuJoCo 载入 URDF 时不做严格 schema 校验且默认 `fusestatic` / `discardvisual` 等行为与 MJCF 不同；正式仿真与控制训练应转为原生 MJCF，借助 `<include>` 补充执行器、传感器延迟（`nsample` / `delay`）与接触参数后检查等效惯量盒与 `fwdinv`。
- **与 `mocap` 体交互时加软焊约束**：直接驱动 `mocap="true"` 刚体缺少相对速度项且接触力易偏小，官方建议额外挂一个普通 `<body>` 并用带 `solref` / `solimp` 的 `<equality><weld>` 连接。

## 局限与风险

- **不兼容带全局 `<world>` 与原生多传感器模型的跨引擎标准**：复杂多传感器渲染/世界编排常与 [OpenUSD / SDFormat](../comparisons/urdf-vs-mjcf-vs-sdf-vs-openusd.md) 混用，需通过单真值源导出与 Sim2Sim 回归对齐。
- **混用角度单位的 `<include>` 陷阱**：`compiler/angle` 为全局最后一次定义生效，若主文件与被包含文件分别使用 `radian` 与 `degree` 会导致静默错位。
- **椭圆摩擦锥下的稳态慢滑移**：由于摩擦维度在 MuJoCo 约束公式中纯阻尼无位置残差，持续切向载荷下可能出现微小稳态滑移，需按需调整 `impratio` 或 `noslip_iterations`。

## 关联页面

- [MuJoCo（物理引擎）](../entities/mujoco.md) — 消费 MJCF 的物理引擎、求解器管线与 MJX / Warp / Menagerie 生态入口
- [solref（MuJoCo 约束参考加速度与软硬度参数）](./solref.md) — MJCF 接触与等式约束的弹簧–阻尼参考与阻抗 `solimp` 混合规则
- [URDF（统一机器人描述格式）](./urdf-robot-description.md) — ROS 生态单树描述格式及与 MJCF 的互转入口
- [URDF vs MJCF vs SDFormat vs OpenUSD](../comparisons/urdf-vs-mjcf-vs-sdf-vs-openusd.md) — 四大机器人描述格式在拓扑、惯量、执行器、传感器与碰撞约定上的全维选型对比
- [连杆与转子惯量（Robot Link and Rotor Inertia）](./robot-link-and-rotor-inertia.md) 与 [Armature 建模](./armature-modeling.md) — MJCF 惯量与 `armature` 物理分账原则
- [人形机器人并联关节解算](./humanoid-parallel-joint-kinematics.md) 与 [G1 推杆踝闭链 MuJoCo 建模](../entities/g1-pushrod-ankle-closed-loop-modeling.md) — `<equality>` 与 `<tendon>` 闭链建模实战
- [仿真物理保真度知识链](../queries/simulation-physics-fidelity.md) — 在「几何/惯量 → 刚体动力学 → 接触/摩擦 → 执行器」四层物理保真度链路中定位 MJCF 的参数建模边界
- [机器人建模与数字孪生纵深路线](../../roadmap/depth-robot-modeling-digital-twin.md#stage-2-描述格式与资产管线urdf--mjcf--sdf--openusd) — Stage 2 描述格式与 Stage 3 闭链/执行器主线

## 参考来源

- [MuJoCo 官方文档通读（Overview / Computation / Modeling 三章）](../../sources/papers/mujoco_reading_official_docs_computation_overview.md) — 基于 `mujoco.readthedocs.io/en/stable/modeling.html` 的 MJCF 机制、默认类、执行器、接触参数、Flex 与 Tips 全节核对
- [MuJoCo 官方仓库归档](../../sources/repos/mujoco.md) — C/C++ 核心、Python `mjSpec` 与工具链入口
- [MuJoCo Menagerie 仓库归档](../../sources/repos/mujoco-menagerie.md) — 工业与学术标准机器人 MJCF 资产库
- [robot_descriptions.py 仓库归档](../../sources/repos/robot-descriptions-py.md) — Python 统一加载 URDF / MJCF 模型入口

## 推荐继续阅读

- [MuJoCo Modeling 官方文档](https://mujoco.readthedocs.io/en/stable/modeling.html)
- [MuJoCo XML Reference 官方文档](https://mujoco.readthedocs.io/en/stable/XMLreference.html)
