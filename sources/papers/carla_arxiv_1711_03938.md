# CARLA: An Open Urban Driving Simulator（CoRL 2017）

> 论文来源归档（ingest）

- **标题：** CARLA: An Open Urban Driving Simulator
- **缩写：** CARLA
- **类型：** paper / simulator / autonomous-driving / ue4 / benchmark
- **作者：** Alexey Dosovitskiy、German Ros、Felipe Codevilla、Antonio Lopez、Vladlen Koltun
- **机构：** Intel Labs、Toyota Research Institute（TRI）、Computer Vision Center（CVC）
- **会议：** *Conference on Robot Learning (CoRL)*，2017（arXiv:1711.03938v1）
- **arXiv：** <https://arxiv.org/abs/1711.03938>
- **PDF：** <https://arxiv.org/pdf/1711.03938v1>
- **代码：** <https://github.com/carla-simulator/carla>（**已开源**，MIT；归档见 [`sources/repos/carla.md`](../repos/carla.md)）
- **核对范围：** 全文通读（§1–§6：UE4 服务器–客户端 Socket 架构、多模态视觉/语义/深度传感器与天气预设、Town 1/2 上模块化规划 vs 条件模仿学习 CIL vs A3C RL 基准对比）
- **通读：** 已完成
- **入库日期：** 2026-11-30
- **一句话说明：** 开源的 Unreal Engine 4 高保真驾驶与极限操控仿真器，以 C++/UE4 服务端与 Python 客户端解耦提供可控天气、多传感器物理反馈与极限轮胎滑移接口，成为 `drift_drl` 等视觉与高速漂移控制算法的重要训练平台。

---

## 核心摘录（来自论文全文）

### 1. 服务器–客户端架构与车辆动力学控制面（§3）

- **解耦架构：** Unreal Engine 4 渲染与 PhysX 车辆动力学运行于服务端，通过低开销通信协议向 Python 客户端同步推流传感器帧（RGB、真实深度、像素级语义分割、碰撞/越线事件）并接收连续控制量 `[throttle, steer, brake]` 与手刹/倒挡指令。
- **扩展车辆物理调参（竞速/漂移社区应用基础）：** 虽然 CoRL 2017 原论文聚焦城市道路（Town 1/2 与 18 组天气预设）下 MP / 条件模仿学习 CIL / A3C RL 的泛化对比，但因 CARLA 允许暴露并调校 `PhysicsControl`（单轮横向/纵向摩擦curve、质量、重心偏移、前后驱扭矩分配与悬挂阻尼），使 `caipeide/drift_drl`、`ustcly/DOA` 等高速漂移控制研究能够直接在其自定义弯道地图上触发可控过度转向。

### 2. 在竞速路线中的定位与边界（对比 F1TENTH Gym / GT7）

- **长处：** 真实三维照明阴影、大视野道路景观（视觉 RL / 端到端漂移验证必备）、支持多动态障碍车交互。
- **边界：** 默认 PhysX 轮胎参数面向街道安全而非高保真 Pacejka 极限摩擦圆；单实例图形渲染开销较大，纯状态空间超大规模并发（>1000 env）远慢于专用纯动力学向量化环境（如 `xcar-rlgpu` / `f1tenth_gym`）。

## 对 wiki 的映射

- 实体页：[CARLA](../../wiki/entities/carla.md)
- 相关工作：[drift_drl](../../wiki/entities/drift-drl.md)
- 纵深路线：[AI 竞速赛车纵深路线](../../roadmap/depth-car-racing.md) Stage 6
