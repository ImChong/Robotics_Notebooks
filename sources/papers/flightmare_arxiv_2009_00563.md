# Flightmare: A Flexible Quadrotor Simulator（CoRL 2020）

> 论文来源归档（ingest）

- **标题：** Flightmare: A Flexible Quadrotor Simulator
- **缩写：** Flightmare
- **类型：** paper / simulator / quadrotor / drone-racing / reinforcement-learning / unity
- **作者：** Yunlong Song、Selim Naji、Elia Kaufmann、Antonio Loquercio、Davide Scaramuzza
- **机构：** 苏黎世大学 Robotics and Perception Group（UZH-RPG）、Intel Labs
- **会议：** *Conference on Robot Learning (CoRL)*，2020（arXiv:2009.00563v2）
- **arXiv：** <https://arxiv.org/abs/2009.00563>
- **PDF：** <https://arxiv.org/pdf/2009.00563v2>
- **代码：** <https://github.com/uzh-rpg/flightmare>（**已开源**）
- **核对范围：** 全文通读（§I–§V：解耦物理引擎与 Unity 渲染后端、ZeroMQ 桥接、并发吞吐基准与 OpenAI Gym RL 飞越/竞速基线、点云提取与 VR 人机交互）
- **通读：** 已完成
- **入库日期：** 2026-11-30
- **一句话说明：** UZH-RPG 开源的高并发四旋翼仿真器，通过物理引擎与 Unity 高保真视觉渲染彻底解耦（C++ 物理高达 `200,000 Hz`、RGB-D 视觉高达 `230 Hz`），成为 Swift 等冠军级视觉无人机竞速 RL 的核心仿真基座。

---

## 核心摘录（来自论文全文）

### 1. 架构解耦：为什么竞速无人机 RL 需要把“物理步进”与“照片级渲染”拆开？

- 传统单体仿真器（如 Gazebo / AirSim）将刚体积分、相机渲染和 ROS 通信强绑在一起：只要开图像渲染，千并发 RL 训练吞吐就跌至数十 Hz；如果只用轻量刚体，又缺少视觉特征、光影与遮挡。
- **Flightmare 解耦双引擎设计：**
  - **Flightlib（C++/Eigen）：** 多线程并行刚体+电机一阶滞后+气动阻力仿真，单 CPU 核即可达数万 Hz，在多线程下聚合步进速率最高可突破 **`200,000 Hz`**（百机并发场景）。
  - **Flightrender（Unity HDRP via ZeroMQ）：** 需要合成视觉数据时按需连接 Unity 场景（森林、废弃工厂、竞速门赛道），RGB/深度/语义分割图像渲染可达 **`230 Hz`**，并支持一键导出环境精细 PLY 3D 点云供避障路径规划使用。

### 2. 开源生态与基准实验（§IV）

- 提供标准 `OpenAI Gym` 包装器与 PPO 稳定基线（如四旋翼从大倾角高速倒扣态快速稳定、穿过窄框与动态障碍避让），支持传感器（FOV、运动模糊参数、IMU 噪声）和物理（质量/惯量/推力常数）域随机化注入。

## 对 wiki 的映射

- 实体页：[Flightmare](../../wiki/entities/flightmare.md)
- 任务页：[自主无人机竞速](../../wiki/tasks/autonomous-drone-racing.md)
- 纵深路线：[AI 竞速无人机纵深路线](../../roadmap/depth-drone-racing.md) Stage 5
