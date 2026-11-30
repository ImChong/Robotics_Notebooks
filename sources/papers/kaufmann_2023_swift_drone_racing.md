# Champion-level drone racing using deep reinforcement learning（Nature 2023 / Swift）

> 论文来源归档（ingest）

- **标题：** Champion-level drone racing using deep reinforcement learning
- **缩写：** Swift
- **类型：** paper / autonomous-drone-racing / reinforcement-learning / perception / sim2real
- **作者：** Elia Kaufmann、Leonard Bauersfeld、Antonio Loquercio、Matthias Müller、Vladlen Koltun、Davide Scaramuzza
- **机构：** 苏黎世大学（UZH-RPG）、Intel Labs
- **期刊：** *Nature*，Vol. 620, pp. 982–987，2023-08-30
- **DOI：** <https://doi.org/10.1038/s41586-023-06419-4>
- **PDF：** <https://rpg.ifi.uzh.ch/docs/Nature23_Kaufmann.pdf>
- **代码：** **未开源**（论文 Code Availability 明确标注训练框架与机载运行代码未公开；同团队相关前序基础组件见 `uzh-rpg/flightmare`、`uzh-rpg/agilicious`、`uzh-rpg/rpg_time_optimal`）。
- **核对范围：** 全文通读（主正文、Fig. 1–4 实测结果、Methods、Code/Data Availability）
- **通读：** 已完成
- **入库日期：** 2026-11-30
- **一句话说明：** Swift 将纯机载单目视觉感知（门框角点 CNN + VIO + 残差校准卡尔曼滤波）与在残差增强高保真仿真中以 PPO 训练的控制策略结合，在真实赛道一对一对决中以 15/25 胜率首次击败三位人类 FPV 世界冠军。

---

## 开源与复现核查（步骤 2.5）

- **论文官方声明（Code Availability）：** Swift 完整的训练策略流水线与机载竞争代码**未开源**；底层飞行器软件栈（Agilicious）、高并行仿真器（Flightmare）及部分轨迹基准已有独立开源仓库。

## 核心摘录（来自论文全文）

### 1. 系统两段式解耦架构：机载感知—状态估计 + RL 策略

- **观测输入（全机载、无外部 Vicon 闭环）：**
  1. 机载前视全局快门 RGB 相机与硬件同步 IMU 运行 VIO；
  2. 门框角点检测网络识别即将穿过的赛道门框二维角点与可见性；
  3. 扩展/无迹 Kalman 滤波器融合 VIO 与门框几何约束（已知赛道门坐标先验，但存在光照变化、运动模糊、漏检/漂移），输出估计状态 \([\hat{\mathbf{p}}, \hat{\mathbf{R}}, \hat{\mathbf{v}}, \hat{\boldsymbol{\omega}}]\)。
- **控制策略：** 轻量 MLP 策略由 **PPO** 在仿真中训练，以 **100 Hz** 输出集合推力与机体系角速度指令（**CTBR**：\(c, \boldsymbol{\omega}_{\text{cmd}}\)），下发给机载 Betaflight / 底层角速度飞控。

### 2. 从仿真到冠军对决的两项关键 Sim2Real 技术

1. **残差物理与空气动力模型校准：** 在名义刚体与一阶电机模型之外，通过少量真实赛道实飞日志辨识空气动力残差阻力、推力缩放与电池衰减特性。
2. **感知噪声与延迟非参数建模：** 直接记录机载 VIO 漂移、门框角点检测像素误差、丢失率及图像–飞控端到端延迟统计，在仿真观测注入同等随机延迟与视觉噪声，避免策略依赖“理想真值状态”。
- **奖励设计：** 门框中心进度奖励 + 最小时间激励 + 视线对准辅助 + 过门碰撞安全边界 + 动作平滑惩罚；**直接端到端优化过门进度与最短耗时，而非先拟合预计算多段多项式再跟踪**。

### 3. 实验成绩与工程边界

- **正面淘汰对决（瑞士 Dübendorf 真实 75×35 m 机库 7 门 3 圈赛道）：** 对阵三位世界冠军飞手（Alex Vanover、Thomas Bitmatta、Marvin Schaepper），在公平硬件与多局赛制下 Swift 赢下 **15 / 25 场正式比赛**（含多轮最快单圈 **17.47 s vs 人类最快 17.99 s**，速度突破 **100 km/h**，峰值加速度超过 **5g**）。
- **与人类对比的优势与局限：** 人类起飞阶段策略灵活、环境光照骤变（逆光）鲁棒；Swift 在连续高速弯切线（如 Split-S）一致性与反应极值上占优，但仍要求赛道门框大致几何地图先验、特定光照下容易因视觉检测失效而坠机。

## 对 wiki 的映射

- 实体页：[Swift：Deep RL 冠军级无人机竞速](../../wiki/entities/paper-swift-drone-racing.md)
- 任务页：[自主无人机竞速](../../wiki/tasks/autonomous-drone-racing.md)
- 纵深路线：[AI 竞速无人机纵深路线](../../roadmap/depth-drone-racing.md) Stage 4
