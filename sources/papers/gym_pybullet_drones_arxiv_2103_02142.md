# Learning to Fly — a Gym Environment with PyBullet Physics for Reinforcement Learning of Multi-agent Quadcopter Control（IROS 2021）

> 论文来源归档（ingest）

- **标题：** Learning to Fly — a Gym Environment with PyBullet Physics for Reinforcement Learning of Multi-agent Quadcopter Control
- **缩写：** gym-pybullet-drones
- **类型：** paper / simulator / quadrotor / multi-agent / pybullet / rl
- **作者：** Jacopo Panerati、Hehui Zheng、SiQi Zhou、James Xu、Amanda Prorok、Angela P. Schoellig
- **机构：** 多伦多大学 UTIAS Dynamic Systems Lab（DSL）、剑桥大学
- **会议：** *IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)*，2021（arXiv:2103.02142v3）
- **arXiv：** <https://arxiv.org/abs/2103.02142>
- **PDF：** <https://arxiv.org/pdf/2103.02142v3>
- **代码：** <https://github.com/utiasDSL/gym-pybullet-drones>（**已开源**，MIT；归档见 `sources/repos/gym_pybullet_drones.md`）
- **核对范围：** 全文通读（§I–§V：Crazyflie 2.x URDF 动力学、阻塞阻力/地面效应/下洗气流效应建模、视觉与 MARL RLlib/SB3 工作流基准）
- **通读：** 已完成
- **入库日期：** 2026-11-30
- **一句话说明：** 基于 PyBullet 与 Bitcraze Crazyflie 2.x 真实参数构建的轻量开源单机与多智能体四旋翼 RL 环境，内建空气阻力、地面效应与多机下洗气流（downwash）物理效应，并支持视觉 RGB/深度/分割观测与 SB3/RLlib 开箱即用训练。

---

## 核心摘录（来自论文全文）

### 1. 轻量级可微调物理与典型效应建模（§III）

- **标准 URDF 本体：** 建模 Bitcraze Crazyflie 2.x（`cf2x`、`cf2p`），暴露 RPM 电机转速、PID 位置/速度/姿态或一体动作接口；可选外接 Betaflight 风格角速度内环或内建 `DSLPIDControl`（基于 Mellinger 几何控制）作为教学对比或高层规划跟踪内环。
- **三项特色气动扩展：** (1) 二次平方寄生气动阻力；(2) 近地盘面**地面效应**（ground effect）提升有效升力；(3) 多机编队上下穿越时的**下洗气流（downwash）扰动模型**。

### 2. 多智能体（MARL）与视觉感知训练定位（§IV–§V）

- 在 PyBullet + Gym（已迁移至 Gymnasium）API 下提供多机领袖–跟随（leader-follower）与聚散编队任务，原生对接 **Stable-Baselines3** 与 **Ray RLlib**，是无人机控制、RL 与 MARL 算法教学和快速原型验证的轻量级标准基准。
- **与 Flightmare / Isaac Lab 分工：** 单机并发吞吐量（百级步进速率）低于 C++ Flightlib 或 GPU Isaac Lab，视觉也不及 Unity HDRP 逼真；优势在于零 GPU/Unity 编译依赖、纯 Python 快速可改、完整多体碰撞与下洗效果。

## 对 wiki 的映射

- 实体页：[Gym-PyBullet-Drones](../../wiki/entities/gym-pybullet-drones.md)
- 纵深路线：[AI 竞速无人机纵深路线](../../roadmap/depth-drone-racing.md) Stage 5
