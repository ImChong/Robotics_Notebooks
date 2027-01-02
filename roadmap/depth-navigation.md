# 导航（Navigation）

**首屏导读**：

- **为谁**：想让机器人知道自己在哪、该往哪走的人。
- **路径**：Stage 0–5 · 导航栈分层与 ROS 2 → SLAM 与状态估计 → Nav2 与路径规划 → 学习型导航 → VLN 到导航 VLA → 进阶方向。
- **动手入口**　已有地图和定位器时，直接做 [丢失定位后的恢复测试](#lab-d11)。先交定位回放，再接 Nav2。
- **纵深路线**：[运动控制主路线](motion-control.md)的一条分支。

## 按目标选读

<a id="study-guide"></a>

- **起步**　会读坐标变换和时间戳，先在[导航栈](../wiki/overview/navigation-slam-autonomy-stack.md)中分清定位、建图、规划和执行，追踪一次位姿误差如何传到路径起点。
- **任务选读**　已有地图和定位器就做[相似走廊测试](#lab-d11)。T2 回放看首次放行，位置或朝向超差就记误恢复。T3 再接底盘仿真，检查撤销旧路径和停车。
- **研究复现**　从局部重定位扩展到全图搜索，在 [Nav2](../wiki/entities/navigation2.md) 中固定地图、报警时刻与时间预算。按走廊类型配对，放行更快的一组会不会更常误恢复？
- **带回主线**　给 [M03](motion-control.md#module-m03) 交位姿误差、误恢复率和恢复时间分布，另列漏检与超时。

## 路线一览

```mermaid
flowchart LR
  S0["<b>Stage 0</b><br/>全景与前置<br/><em>导航栈分层 / ROS 2</em>"]
  S1["<b>Stage 1</b><br/>SLAM 与状态估计<br/><em>2D/3D LiDAR / VIO 选型</em>"]
  S2["<b>Stage 2</b><br/>经典导航栈<br/><em>Nav2 / costmap / 路径平滑</em>"]
  S3["<b>Stage 3</b><br/>学习型导航<br/><em>分层导航栈 / 扩散策略</em>"]
  S4["<b>Stage 4</b><br/>VLN 主线<br/><em>R2R → NaVid → 导航 VLA</em>"]
  S5["<b>Stage 5</b><br/>进阶方向<br/><em>语义地图 / 主动感知 / OVMM</em>"]

  S0 --> S1 --> S2 --> S3 --> S4 --> S5

  classDef stage fill:#142a3a,stroke:#2ecc71,stroke-width:2px,color:#fff
  class S0,S1,S2,S3,S4,S5 stage
```

## 这条路径怎么用

- 目标读者是想让机器人（轮式底盘、四足或人形）自主从 A 点到 B 点的人——从"有地图按坐标走"一直到"听懂语言指令找目标"
- 核心心智模型：导航是 **定位—建图—规划—执行** 的分层闭环；经典栈解决"往哪走"，学习型与 VLN 解决"语义目标"与"非结构化地形"
- 每个阶段都有前置知识、核心问题、推荐做什么、推荐读什么、学完输出什么

**和主路线的关系：**
- 主路线聚焦关节层运动控制；本路线占据其上的 **任务规划与空间智能层**，输出速度命令或路点给低层执行
- 腿式平台的局部越障在 [感知越障纵深](depth-perceptive-locomotion.md) 展开，本路线聚焦全局导航与语义接地
- "导航到了怎么动手"是 [Loco-Manipulation 纵深](depth-loco-manipulation.md) 的主题，Stage 5 的 OVMM 方向是两条路线的交汇点

---

<a id="navigation-ros2-foundations"></a>

## Stage 0 全景与前置：导航栈分层与 ROS 2

**先建立分层直觉：语义目标、全局路径、局部运动、底层执行各在哪一层，谁给谁下命令。**

### 前置知识
- Python / C++ 基础
- 对坐标变换（旋转矩阵、四元数、TF 树）有基本概念

### 核心问题
- 导航栈为什么分层：语义 / 全局 / 局部 / 执行各解决什么、接口是什么（`cmd_vel`、路点、关节命令）
- ROS 2 在导航系统里扮演什么角色（节点、话题、TF、生命周期）
- 轮式 / 四足 / 人形平台的导航栈差异主要在哪一层

### 推荐做什么
- 用 PythonRobotics 跑通 EKF 定位、A* / RRT* 规划、DWA 局部避障的教学示例，建立算法直觉
- 初次接触 ROS 2 时，先做[话题录放练习](motion-control.md#beginner-project-supplement)。确认处理节点能消费录制数据，再接仿真传感器。
- 装一个 ROS 2 工作空间，用 turtlebot 仿真跑通"建图 → 定位 → 点到点导航"闭环

### 推荐读什么
- [导航·SLAM·自动驾驶开源栈总览](../wiki/overview/navigation-slam-autonomy-stack.md) — 本路线的开源栈地图总入口
- [ROS 2 基础](../wiki/concepts/ros2-basics.md)
- [PythonRobotics](../wiki/entities/python-robotics.md) — 算法层入门示例集
- [分层四足导航栈](../wiki/concepts/hierarchical-quadruped-navigation-stack.md) — 腿式平台的分层参照

### 学完输出什么
- 能画出一张四层导航栈框图并标出每层的输入输出
- 一个跑通的 ROS 2 建图 + 导航仿真 demo

---

## Stage 1 SLAM 与状态估计

**"我在哪"是一切导航的前提：2D/3D 激光、视觉与惯性各有一条成熟工具链。**

**经典激光 SLAM 补课**： [自动驾驶与机器人中的 SLAM 技术八章一手资料索引](../references/papers/slam-autonomous-driving-robotics-course-primary-reading.md) 逐项覆盖惯导与预积分、2D/3D 扫描匹配、松紧耦合 LIO、地图切片和融合定位，可用作者配套源码定位实现。

### 前置知识
- Stage 0 内容
- 理解贝叶斯滤波 / 最小二乘的基本思想

### 核心问题
- 2D 激光 SLAM（slam_toolbox / Cartographer）与 3D LIO（FAST-LIO / LIO-SAM）各适合什么场景
- 视觉 SLAM（ORB-SLAM3 / VINS）与激光路线的失效模式差异（弱纹理、动态物体、光照）
- 里程计漂移、回环检测与全局一致性怎么权衡
- 状态估计与传感器融合怎么给下游提供稳定位姿

### 推荐做什么
- 用 slam_toolbox 在仿真里建一张 2D 地图，再用 [AMCL](../wiki/entities/nav2-amcl.md) 重定位（固定 Humble 参数，分别核验 map→odom、粒子数与错误恢复率）
- 拿一个公开数据集跑 FAST-LIO 与 ORB-SLAM3，各自记录漂移与失效场景

<a id="lab-d11"></a>

### 在两条相似走廊里验证重定位

先按 [M03 观测对时](motion-control.md#module-m03)对齐传感器、里程计和仿真真值。用同一张地图，分别在有独特标志的位置和两条重复走廊中，把**仿真底盘**移到另一处，保留原定位器状态。每回合注入一次，记时刻 `t0`。另留正常通行组，统计误停次数。

1. **T2 回放**　固定起终点、观测序列和丢失检测器。用同一次报警触发局部重定位和全图重定位，分别记录首次允许继续导航的时刻。例如连续 5 帧扫描匹配通过，且位置、航向方差均低于各自阈值才放行。阈值用调试集确定。真值只供离线判分。
2. **T3 闭环**　检测到丢失即撤销旧路径并在仿真中受控停车。候选位姿通过恢复条件后才允许重规划。记录首次放行时刻 `t1`，未检出、旧指令仍在执行和恢复后未到目标都保留日志。

**验收**　按走廊类型分组。示例用 10 秒窗口，首次放行时地图系位置误差不超过 0.20 m、最短航向角差不超过 5°，两项同时达标记成功。放错位置或朝向记误恢复，即使后来改正也保留这次失败。未检出或窗口内未放行分别记漏检或超时。四类合计应等于注入次数。

提交恢复成功率和误恢复率，分母均为全部注入回合。另报成功回合 `t1 − t0` 的中位数和 P95，无成功样本时留空。T3 再报全部注入回合的任务到达率。若两种方法放行一样快，检查[相似地图误匹配](../wiki/entities/lidar-localization-ros2.md)是否让其中一组更常走错走廊。

### 推荐读什么
- [DMap](../wiki/entities/paper-dmap.md) — 在离线照片/视频上优化相机轨迹与深度，比对标定和 ATE 协议，不把离线耗时当控制环频率。


- [AdaFF-SLAM](../wiki/entities/paper-adaff-slam.md)：稀疏定位、低频稠密映射与在线 LoRA 适配异步预算。

- [R²：共享几何回归式点云配准](../wiki/entities/paper-r2-registration.md) — Stage 1 成对 LiDAR/点云相对位姿候选模块；低重叠鲁棒性、TTA 尾延迟和定位后端需分开验收，非完整 SLAM。
- [HyViGS-SLAM](../wiki/entities/paper-hyvigs-slam.md) — Stage 1 异步经典 VIO 与 GFM/3DGS 建图，对照定位 FPS 与地图排空时间。
- [SLAM-All-In-One](../wiki/entities/slam-all-in-one-zhouyong1234.md) — 中文笔记、省时定位源码；各子项目的构建和许可分别检查。
- [USB-LiDAR-VL53L9](../wiki/entities/usb-lidar-vl53l9.md) — 传感输入工程例：可追溯面阵深度、USB 帧与投影预览，不是定位或建图算法。
- [LiDAR / LIO / VIO 开源选型对比](../wiki/comparisons/lidar-slam-lio-vio-selection.md) — 选型主入口
- [SLAM Toolbox](../wiki/entities/slam-toolbox.md)、[Cartographer](../wiki/entities/cartographer.md)、[FAST-LIO](../wiki/entities/fast-lio.md)、[ORB-SLAM3](../wiki/entities/orb-slam3.md)
- [LiDAR 与深度相机选型及融合](../wiki/comparisons/lidar-depth-camera-selection.md) — 从失效覆盖、量程和同步误差确定感知配置。
- [State Estimation](../wiki/concepts/state-estimation.md) 与 [Sensor Fusion](../wiki/concepts/sensor-fusion.md)
- [Nav2 AMCL（Humble 1.1.18）](../wiki/entities/nav2-amcl.md) — 2D 已知地图定位与 TF/激光/odom 接口；理论源头：[MCL 1999](../wiki/entities/paper-mcl-1999.md)、[KLD-Sampling 2001](../wiki/entities/paper-kld-sampling-2001.md)、[Robust MCL 2001](../wiki/entities/paper-robust-mcl-2001.md)。
- [MERLoc](../wiki/entities/paper-merloc.md) — 预渲染可通行空间的 3DGS 参考视图，以空间姿态近邻替代纯外观检索。
- [Lightning-LM](../wiki/entities/lightning-lm.md) — ROS 2 激光惯性建图与分块地图定位；回环和二维栅格可选，离线 3DGS 不在定位闭环里。
- [lidar_slam：点云制作与跨会话地图维护](../wiki/entities/rsasaki-lidar-slam.md) — 对照 rosbag → Autoware 地图包、长时地图冷启动与变化更新的实验边界。
- [GN10 PointCloud Localization](../wiki/entities/gn10-pointcloud-localization.md) — 已有静态地图上的 ESDF + CUDA 3D 纹理扫描匹配；从无手动初始位姿到丢失后的全局重定位，区别于 FAST-LIO 的连续里程计 / 建图。
- [lidar_localization_ros2](../wiki/entities/lidar-localization-ros2.md) — 预建 PCD/PLY 地图中的 BBS 全局初始化 + NDT/GICP scan-to-map，支持无 GPS / 无手动首位姿的 ROS 2 定位，另需警惕对称地图误匹配；与上条 GN10 的 ESDF/CUDA 实现互补。
- [Ultra-Fusion](../wiki/entities/paper-ultra-fusion-multi-sensor-slam.md) — 韧性多传感器融合前沿
- [CO-Calib](../wiki/entities/paper-co-calib-multi-fisheye-calibration.md) — 多鱼眼标定 failure-oriented 分析：可观测性引导选帧将 Kalibr 类管线成功率 68.1%→99.3%，多相机 VIO/SLAM 外参标定的前置工具
- [visloc-rs：Rust SfM / 双目惯性 SLAM / 3DGS / 地图定位](../wiki/entities/visloc-rs.md) — Stage 1 的 Rust/wgpu 一体化工程案例：Basalt 移植的 VIO、跨会话地图定位与 Nav2 仿真集成；照片 3DGS 不自动成为碰撞物理场景。
- [Memor](../wiki/entities/paper-memor.md) — Stage 1 共享几何记忆、可重读旧位姿及 Stage 3 路点查询；PointBench 仿真闭环仍需里程计尺度与 MPPI，墙钟延迟另测。
- [LingBot-Map 2.0](../wiki/entities/paper-lingbot-map-v2.md) — Stage 1 学习型视觉里程计和稠密几何：对比纯在线基座与可修订关键帧的研究版，不等同于具米制尺度的 VIO。
- [Stereo_VO](../wiki/entities/stereo-vo-twin-vo.md) — 双目米制 VO，ROS 2 与 GTSAM 滑窗优化，配 11 模块 C++ 课程。
- [RigVis：双目 SLAM + 松耦合 ESKF + 稠密地图](../wiki/entities/rigvis.md) — Stage 1 C++17 实现：ORB/PnP、Ceres BA/回环、SGBM；独立 VIO 输出、可选（默认关闭）ICP；KITTI 00 作者报告 1.20% / 2.81 m，未独立复现。
- [SLAMFormer-∞](../wiki/entities/paper-slamformer-infinity.md) — memory-conditioned 几何 Transformer 统一流式前端与 PGGO 联合后端，无界长程单目稠密 SLAM；KITTI/Waymo 上 ATE 与稠密几何相对 VGGT-Long 均改善，演示 >17 km 城市驾驶一致地图；官方仓占位，推理代码待发布
- [SE(3)-LIVOM](../wiki/entities/paper-se3-livom.md) — 双 LiDAR / IMU / 相机，内点反馈降采样与异步子图 BA；GrandTour 测试平均 ATE 1.40 cm，GPL-2.0 源码已开放。
- [KILVO](../wiki/entities/paper-kilvo.md) — 人形运动学–惯性–激光–视觉里程计，异步–顺序混合 ESIKF + 无额外传感器接触估计 + 模态失效自适应；真机端到端均值 0.0145 m、输出 1 kHz；已开源（ROS Noetic C++ GPL-2.0 + 15 段 rosbag）
- [VIStream（MBZUAI）](../wiki/entities/paper-vistream-mbzuai.md) — 单目惯性与流式三维模型的紧耦合案例，串联短窗初始化、退化视觉跟踪和度量点云评测。
- [ABot-Recon](../wiki/entities/paper-abot-recon.md) — 阿里 AMap CV Lab，固定 12 帧局部上下文的单目 RGB 长视频流式 3D 重建，状态不随序列长度增长；Oxford Spires ATE 4.35 m（约 −40%），与 SLAMFormer-∞ 同属单目稠密流式 SLAM 前沿；已开源（GitHub + HF 权重）
- [CIO-LIO：协方差感知激光惯性里程计](../wiki/entities/cio-lio.md) — IMU 去畸变扫描匹配局部平面/高斯体素地图，并随每帧里程计输出位姿协方差
- [ain_slam](../wiki/entities/ain-slam.md) — ROS 2 Jazzy 固定滞后 LIO 与可选全局位姿图，比较公共时间戳误差与完整输入的尾延迟。

### 学完输出什么
- 能为给定平台（室内 AMR / 野外四足 / 手持建图）选出合理的 SLAM 配置
- 对激光 / 视觉两条路线的失效模式有第一手记录

---

## Stage 2 经典导航栈：Nav2 与路径规划

相关阅读：[iPlanner](../wiki/entities/paper-iplanner.md)（学习局部路径，离线地图监督）与 [Microduck ToF 避障](../wiki/entities/article-nvidia-microduck-obstacle-avoidance.md)（固定行走策略、学习速度修正）；输出层级不同，不能互换。

**ROS 2 时代的导航中枢：把地图、定位、全局规划、局部控制拼成一个可靠闭环。**

### 前置知识
- Stage 1 内容

### 核心问题
- Nav2 的行为树架构：全局规划器、控制器、恢复行为怎么协作
- costmap 分层（静态 / 障碍 / 膨胀）与参数调优的常见坑
- 全局路径为什么还要平滑：曲率连续、可跟踪的轨迹怎么优化出来
- 四足 / 人形接 Nav2 时，`cmd_vel` 接口与步态执行的适配问题

### 推荐做什么
- 在仿真里完整调一遍 Nav2：换全局规划器、调 costmap 膨胀半径、观察狭窄通道通过率
- 给一条 A* 路径加平滑优化（最小化 jerk / 曲率），对比跟踪误差

### 推荐读什么
- [Navigation2（Nav2）](../wiki/entities/navigation2.md)
- [轮式漫游车视觉导航栈](../wiki/entities/paper-kodii-rover-navigation.md) — Stage 2 实车案例，从箭头和路锥生成地图目标，用 Smac Hybrid 与 P 跟踪接入 STM32，并分开验证行驶与原地搜索。
- [轮式机器人地形通过性](../wiki/concepts/wheeled-robot-terrain-traversability.md) — 在给轮式底盘配置地图与局部规划之前，先确认坡道、台阶及横沟的独立通行边界。
- [GN10 Robot System（2026 荒川高专机器人系统）](../wiki/entities/tmcit-ararobo-2026a-gn10-system.md) — Stage 2 竞赛工程实例：静态地图 costmap、8 邻接 A*、路径平滑与跟踪，通过 ROS 2/UDP 接入 STM32/FDCAN；不是 Nav2 原版。
- [平滑导航路径生成](../wiki/methods/smooth-navigation-path-generation.md)
- [RoamerX（智身四足导航栈）](../wiki/entities/roamerx-navigation.md) — Nav2 在四足上的增强实践
- [Isaac ROS Visual SLAM](../wiki/entities/isaac-ros-visual-slam.md) — GPU 加速感知建图选项
- [EchoNav：证据式鸟瞰占用补全视觉导航](../wiki/entities/paper-echonav.md) — 将短时 RGB 历史解码为带预测可靠性的局部 BEV 占用图，接入经典路径规划器

### 学完输出什么
- 一个调通的 Nav2 仿真系统，能在含障碍环境里可靠点到点
- 一份自己的 costmap / 规划器调参笔记
- 一段[重定位回放](#lab-d11)，将丢失、停车、放行、重新规划和到达按同一时钟标注。

---

## Stage 3 学习型导航

**经典栈在非结构化环境与"无先验地图"场景遇到天花板：学习型方法从这里接手。**

### 前置知识
- Stage 2 内容
- 了解 RL 与模仿学习基本概念（[RL 纵深](depth-rl-locomotion.md) / [模仿学习纵深](depth-imitation-learning.md) Stage 0–1 水平）

### 核心问题
- 分层学习导航：语义目标 → 全局路径 → 局部策略怎么分层训练与组合
- 无显式地图导航（HiPAN）怎么只靠机载深度在窄通道 / 死胡同里决策
- 扩散策略导航（NoMaD / NavDP）为什么适合多峰的"往哪走"分布
- 人形第一视角导航（EgoNav / LookOut / FocusNav）与轮式平台的差异

### 推荐做什么
- 复现一个开源学习型导航工作（NoMaD / NavDP 类）在仿真里的训练或推理
- 把学习型局部策略接到 Stage 2 的全局规划下，跑长距离混合任务

### 推荐读什么
- [海马预测地图（后继表示）](../wiki/entities/paper-hippocampus-predictive-map-2017.md) — 从策略条件折扣未来访问估计出发比较奖励重估与地图变化；理论背景，非完整导航栈。

- [MatNWM](../wiki/entities/paper-matnwm.md) — 对比密采样生成与少步候选打分，先在离线轨迹上看排序稳定性；不当成闭环导航成绩。

- [On Evaluation of Embodied Navigation Agents](../wiki/entities/paper-rcl-1807-06757-on-evaluation-of-embodied-navigation-agents.md) — 明确 PointGoal 等目标规格、测地距离和 SPL 的报告口径。
- [分层四足导航栈](../wiki/concepts/hierarchical-quadruped-navigation-stack.md) 与 [HiPAN](../wiki/methods/hipan.md)
- [NoMaD](../wiki/entities/paper-notebook-nomad-goal-masked-diffusion-policies-for-navigat.md)、[NavDP](../wiki/entities/paper-notebook-navdp-learning-sim-to-real-navigation-diffusion.md) 与 [OccPlanner](../wiki/entities/paper-occplanner-2608-14160.md) — 从目标条件扩散策略到占据条件 PixelGoal 规划
- [DriveSTA（驾驶域多候选规划）](../wiki/entities/paper-drivesta.md) — Stage 3 跨域对照：离线轨迹备选评分 + JEPA 时序精修；NAVSIM/HUGSIM 公路驾驶基准不等同于室内机器人导航，论文原文与附录已核对。
- [RAIBO-Wagon：四足牵引拖车窄道导航](../wiki/entities/paper-raibo-wagon-legged-towing-navigation.md) — Stage 3「学习先验 + 预测控制」实例：CFM 热启动 FDM-MPPI，联合预测本体与拖车扫掠碰撞；15 m 真机 34/40，代码暂未开放。
- [EgoNav](../wiki/entities/paper-notebook-egonav.md)、[LookOut](../wiki/entities/paper-notebook-lookout.md)、[FocusNav](../wiki/entities/paper-notebook-focusnav.md) — 人形导航深读锚点
- [RAVEN](../wiki/entities/paper-raven-rl-adaptive-visibility-graph-mpc.md) — RL 只改可见图障碍膨胀，cf-MPC 保约束的人形混合导航（Booster T1；未开源）
- [SRL-MPC](../wiki/entities/paper-srl-mpc.md) — 学习只调有界 MPC 参数，局部优化用真实底盘轮廓避碰；对照 iCrowdNav 的直接策略，注意软安全约束与仿真评测边界。
- [SRU](../wiki/entities/paper-sru-spatially-enhanced-recurrent-memory.md) — 给 RNN 补空间配准能力的循环单元，端到端 RL 无地图导航，Unitree B2W 真机零样本 50–120 m 长程目标导航
- [iCrowdNav](../wiki/entities/paper-icrowdnav.md) — RGB-D **BEV + I²Former 姿态意图** 的人群导航 PPO；相对 DWA/DRL-VO 提升私人空间合规，真机零样本（MIT 源码已开源，缺权重与 Nucleus USD 场景）
- [SPLC](../wiki/entities/paper-splc.md) — **自动社交偏好准则** 学 Offline RL 奖励并挂 IQL/CQL/TD3BC；仿真相对手调/人工偏好基线提升成功率，TurtleBot4 真机验证（代码 coming soon）
- [CommNav](../wiki/entities/paper-commnav.md) — **主动向路人打听** 目标时空线索的社交导航（Habitat 3.0c + COMM；ES +10 pp；MIT 源码与 `v1.0.0` 权重已开源）
- [RoamFlow](../wiki/entities/paper-roamflow.md) — MeanFlow 一步（少步）轨迹生成 + IL→RL 任务对齐 + 轨迹评估器筛选；Habitat Gibson SR 68.7%/19.6 ms 全面超 NoMaD/NavDP，Go2 + Orin NX 真机 20 runs SR 1.00；确认未开源
- [X-NavDP](../wiki/entities/paper-x-navdp.md) — NavDP + GQRM 跨本体 RL 后训练（Isaac Lab）；仿真 SR 84.28%、真机 hard case ~65%；**已开源** `NavDP/baselines/x-navdp` + HF 权重（arXiv:2607.28560）
- [HUMEMBR](../wiki/entities/paper-humembr.md) — **身份感知多日记忆** + LLM 工具检索的 PersonEQA / Spot 例行找人（代码已开源；COBD 数据暂私有）
- [接近–安全跟随](../wiki/entities/paper-nav-ps-balance.md)（IROS 2026）— 把人群跟随拆成稀疏奖励 + 独立 cost 阈值（PPO-Lagrangian + DtACI），不再把跟紧和防撞塞进同一个 reward；ID 成功率 78.08%，代码已开源
- [Paper Notebooks · Navigation 分类](../wiki/overview/paper-notebook-category-08-navigation.md) — 深读论文全景入口
- [DejaVenu：变化环境中的无度量空间记忆](../wiki/entities/paper-dejavenu.md) — 将多次巡访 RGB 积累成语义地点图并按地点/时间查询物体状态，为局部导航挑选视觉子目标
- [InJePA：耦合 JEPA 世界模型的意图优先视觉导航规划](../wiki/entities/paper-injepa.md) — 每步先预测目标局部视觉状态再选动作与推演结果，在潜空间展开多步意图规划
- [GLaM / Cog-WM Nav 1.0](../wiki/entities/paper-ebkernel-glam.md) — 地图与航点 latent 联合预测，实际观测才写入地图；区分 SR 与 SPL。
- [Cog-WM Nav 1.1 / 官方路线](../wiki/entities/ebkernel-cog-wm.md) — Text-Topo 实例关系查找与无预建图探索。


### 学完输出什么
- 一个"经典全局 + 学习局部"的混合导航 demo
- 能判断给定场景该用经典栈、学习型还是混合方案

---

## Stage 4 VLN 主线：从 R2R 到导航 VLA

**语义接地登场：让机器人听懂"穿过客厅，在冰箱左侧停下"。**

### 前置知识
- Stage 3 内容
- 对 VLM / LLM 有使用级直觉（[VLA 纵深](depth-vla.md) Stage 0 水平）

### 核心问题
- VLN 任务定义与评价：语言–视觉接地、路径效率，离散动作图 vs 连续环境（R2R → VLN-CE）
- 七年演进的"减负"主线：预训练、拓扑建图、大规模数据生成到视频 VLA（NaVid）
- 四条可复现范式（模块化地图 / LLM 推理 / 扩散端到端 / 导航 VLA）各自的工程门槛
- 腿式平台怎么接 VLN（NaVILA 的"语言 → 中层命令 → locomotion 策略"分层）

### 推荐做什么
- 在 Habitat / Matterport3D 上跑通一个 VLN baseline，提交一次标准评测
- 按四范式路径挑一条复现（推荐从模块化 VLFM 一系入手），记录每步的工程坑

### 推荐读什么
- [DualVLN：慢像素目标与快扩散动作](../wiki/entities/paper-rcl-2512-08186-ground-slow-move-fast-a-dual-system-foundation-m.md) — 对照离散单步导航、物理控制与动态障碍评测。
- [RevolveVLN：演化式自中心记忆](../wiki/entities/paper-revolvevln.md) — 对照持续更新历史视觉内容、显式重算相对坐标，以及仿真成功率与轮式真机展示的边界。
- [IndoorUAV-v2：室内无人机视觉语言导航](../wiki/entities/paper-indooruav-v2.md) — 把跨房间到达、终点误差、路径对齐和碰撞分开评分，注意公开的非物理示例与论文仿真口径不同。
- [StreamVLN：流式视觉与语言导航](../wiki/entities/paper-rcl-2507-05240-streamvln-streaming-vision-and-language-navigati.md) — 对照上下文保留与每步推理时延，复查 Habitat 验证输入。
- [LightNav-0.5](../wiki/entities/lightnav-0-5.md) — 对照程序化场景扩展、全景与针孔输入，以及公开航点服务和不可复现的自建评测边界。
- [LightNav-0.5 Flash](../wiki/entities/lightnav-0-5-flash.md) — Stage 4 端侧导航蒸馏：0.8B 模型在 Orin Nano 稳态客户端 4.99 Hz，八项公开图表 SR 均值 65.60%；注意未见目标能力损失和未公开权重边界。
- [TrackWAM](../wiki/entities/paper-trackwam.md) — 从首帧目标模板和视觉历史生成 SE(2) 航点；对比论文未来状态条件与公开四帧 v1、BFT 共享历史评测。
- [视觉–语言导航（VLN）任务页](../wiki/tasks/vision-language-navigation.md) — 主线索引页
- [Dual-Anchoring](../wiki/entities/paper-dual-anchoring.md) 与 [JOP-VLN](../wiki/entities/paper-joint-on-off-vln.md) — 对照两种偏航处理方法，前者监督指令进度与地标记忆，后者为走偏后的状态补充专家动作并训练纠错。
- [零样本目标导航（Zero-Shot Object Navigation）](../wiki/tasks/zero-shot-object-navigation.md) — VLM 语义推理、Frontier 探索与无需任务训练的开放词汇导航主线
- [CSG-Nav](../wiki/entities/paper-csg-nav.md) — 对照语义证据融合、置信度地图和到达几何门；重点区分仿真成功率、真机25/50与公开代码的实现差异。
- [七类 VLN 基准、开源框架及评测方法](../wiki/comparisons/vln-seven-benchmarks-frameworks-evaluation.md) — R2R / R4R / VLN-CE / CVDN / HANNA / SOON / REVERIE 的官方入口和可比性边界。
- [VLN 10 篇论文技术地图](../wiki/overview/vln-10-papers-technology-map.md) 与 [VLN 开源复现四范式](../wiki/overview/vln-open-source-repro-paradigms.md)
- [Matterport3D Simulator](../wiki/entities/matterport3d-simulator.md) 与 [Habitat-Sim](../wiki/entities/habitat-sim.md)
- [Xbotics 第17讲：VLN 理论](../wiki/entities/xbotics-handbook-lecture-17.md)、[第18讲：VLN 实操与评测](../wiki/entities/xbotics-handbook-lecture-18.md) — 对照任务协议、导航执行与评测指标。
- [NaVILA](../wiki/entities/paper-notebook-navila-legged-robot-vision-language-action-model.md) 与 [Qwen-RobotNav](../wiki/entities/qwen-robot-nav.md) — 腿式 / 通才导航 VLA 锚点
- [AlphaNav](../wiki/entities/paper-alphanav-route-bearing-vln.md) — 小模型直接输出机身方位并用策略访问样本训练，不要求路点落在画面内。
- [Racing the Clock：动作预算条件下目标搜索](../wiki/entities/paper-budget-vln-2611-17442.md)：部分可观测房间级 Bellman 教师与 VLN 学生对齐。
- [ROAM（野外语义风险图 → RL 腿式导航）](../wiki/entities/paper-roam-open-world-legged-navigation.md) — Science Robotics 2026；10.1 km/2.38 km 真机远距离测试，补足低频 VLM 语义与高频运动策略协同的实例。
- [HumanoidVLN](../wiki/entities/paper-humanoidvln.md) — Isaac Sim 首个人形物理 VLN 平台与基准，四本体 RL+PD/MPC、87 场景≥100 m²；JanusVLN 平均 SR 43.55%，G1 DualVLN 20 条 sim–real r=0.935
- [NavVerse](../wiki/entities/paper-navverse.md) — UMich CURLY，Isaac Sim 室内–户外连通导航基准，10k episode（ObjNav/PlaceNav/VLN）+ SR/SPL/CE/安全指标；零样本 VLA 完成率最高、模块化方法最安全，专测"出门后还会不会走"的 transition 失败
- [VTInstructor](../wiki/entities/paper-vtinstructor.md) — 第一视角轨迹压缩为导航关键帧并注入路径/转向/终点提示，生成 VLN 指令并以冻结 follower 验证下游效果
- [Embodied-Navigator / TAMP-Nav](../wiki/entities/paper-embodied-navigator-tamp-nav.md) — 像素到三维 waypoint + 选择性 CoT / 锚点记忆 + 双层 GRPO 的 VLN 策略
- [SuperNav](../wiki/entities/paper-supernav-agentic-navigation.md) — 给预训练 MLLM 配 agent harness（Tools / Skills / 任务进度 / 上下文管理），以视觉点目标连接高层决策与可替换运动后端
- [AgentVLN](../wiki/entities/paper-agentvln.md) — 将可行的 3D 路点投影成像素候选交给 3B VLM，连接阶段化技能、遮挡纠偏和 R2R-CE/RxR-CE 的评测。
- [LeadVLA](../wiki/entities/paper-leadvla.md) — 固定路线上的指定同伴领路：分辨仿真 LSR 与真机简化 SR，以及路径和节奏的职责。
- [OpenXNav](../wiki/entities/paper-openxnav.md) — 开放世界全景与位姿上下文、数字地图、像素目标和双时间尺度异步；户外长程及室内跨楼层真机案例。
- [NavMCP](../wiki/entities/paper-navmcp-long-horizon-navigation.md) — 视觉语言推理 agent + 导航基础模型执行器 + 跨调用证据记忆，支持长时程具身探索与问答
- [BSC-Nav](../wiki/entities/paper-bsc-nav.md) — 地标/路线/认知地图记忆支持多模态目标查询与长程指令；正式版补充数据已核、注意 SR/SPL 口径矛盾。
- [NavProbe](../wiki/entities/paper-agentic-2609-27526.md) — Stage 4 的任务进度核验：动态子目标 + 图结构情景记忆 + 按需视觉/几何取证，允许重开误判已完成的目标；MIT 仿真代码已开放。
- [CoRelNav](../wiki/entities/paper-agentic-2609-27720.md) — 从单机类别目标到并发多机关系导航：语义前沿联合分配、同实例跨视角补证、到达已验证目标；对照团队 SPL 和双轮式机器人部署边界。
- [MCP 空间与语义推理导航](../wiki/entities/paper-mcp-spatial-semantic-navigation.md) — Stage 4 模块化 LLM 目标推理：米制栅格图像 + YAML 语义路点，复用 Cartographer/Nav2；仿真建图覆盖率 97.83%/99.78%，专用源码未发现公开入口。
- [Compass 1](../wiki/entities/paper-compass-1-navigation.md) — 单目 RGB + 稀疏关键帧 / HRM + 三类 VQA，持续历史回溯与 Cosmos3-Edge 视频-动作生成（Go2 真机 254/320，代码待开放）
- [EvolvingNav](../wiki/entities/paper-evolvingnav.md) — 带时间戳 3D 历史转为「到达时刻」世界的预测式 4D 信念，行动→证据→信念修正→记忆更新闭环（云深处 + 浙大）
- [LingBot-Navi](../wiki/entities/paper-lingbot-navi.md) — 蚂蚁 Robbyant：局部重建 3D 视觉 token 复用空间记忆，联合目标定位、重定位与流匹配场景级路径预测（`Robbyant/lingbot-navi` 已开源）
- [NavGPT-3](../wiki/entities/paper-navgpt-3.md) — 分层线程运行时连接 LLM 规划与导航 VLA，含 VLN-CE 仿真与 Go2 真机运行时评测（`metacognitionai/NavGPT-3` 仿真与权重公开）
- [NavBrain-VLN](../wiki/entities/paper-navbrain-vln.md) — 执行反馈重标难例并按需请求冻结 VLM 纠错的自演化导航，真机跑无外援独立策略
- [ABot-AgentOS](../wiki/entities/paper-pai-2607-10350-abotagentos.md) — 高德 AMAP CV Lab 提出的物理机器人通用智能体操作系统：以 Agent Harness 解耦规划/执行/多阶段核验，配类型化可溯源多模态图记忆、跨分割门控自进化资产（evo-assets）与 EmbodiedWorldBench 长程基准（见[阿里巴巴总览](../wiki/entities/alibaba.md)；官方仓库尚未开源）
- [NavRelay：组合式导航中的技能切换执行框架](../wiki/entities/paper-navrelay.md) — 仅当规划器判定语言阶段完成且 Harness 核验证据与执行日志一致时，才切换导航技能或结束任务
- [Fully On-Board：嵌入式全板载实时多模态 VLA 导航](../wiki/entities/paper-fully-on-board.md) — 将多模态路点与停止决策改为单次前向读出，经分组件强类型 TensorRT 部署到 Jetson 并闭环验证

### 学完输出什么
- 一次标准 VLN 基准上的复现与评测记录
- 能说清"导航是否应并入统一 VLA"这个选型问题的两面证据

---

## Stage 5 进阶方向

### 前置知识
- Stage 4 内容

**方向 A：语义地图与 3D 场景图**
- [SuperNav-1.5](../wiki/entities/paper-supernav-1-5.md) — 给二维占用图加可检索的语义节点，通过几何重定位复用旧地图；用换起点的配对回合衡量收益。
- [Memory Is Not Ground Truth](../wiki/entities/paper-memory-is-not-ground-truth.md) — 把语义记忆是否可信与是否仍适合做导航目标分开，避免重复漏检被当成独立证据。
- 从占据栅格到"知道那是什么"的地图表示
- 关键词：[vS-Graphs](../wiki/entities/paper-vs-graphs-visual-slam-scene-graph.md)、[3D 空间 VQA](../wiki/concepts/3d-spatial-vqa.md)

**方向 B：主动感知与无先验地图导航**
- [足式机器人未来十年：使命就绪综述](../wiki/entities/paper-legged-robots-mission-readiness.md) — 主动感知、带时效及受测载荷的可通行性证据与动态障碍预测，服务剩余使命。
- [DisasterWorld](../wiki/entities/paper-disasterworld.md) — 隔离评估真值，在固定预算下衡量多机发现时间与团队路径效率；代码和场景包待公开。
- 视场受限时"为看见而行动"的规划
- 关键词：[FLAP](../wiki/entities/paper-flap-fov-active-perception-3d-navigation.md)、[HiPAN](../wiki/methods/hipan.md)
- 长期具身问答：[Mind Palace Exploration](../wiki/entities/paper-mind-palace-laeqa.md) — 用跨月场景图与 VoI 把历史检索、主动寻视角和时序问答闭成一条链

**方向 C：导航–操作联合（OVMM）**
- [Nav2Manip：统一导航与抓取](../wiki/entities/paper-nav2manip.md) — 结合路线历史、当前视觉与跨坐标动作噪声，比较到达率、最终抓握与无违规成功率。
- 导航终点姿态直接决定操作成败，分阶段流水线的错配怎么闭环
- [MessyNav：把安全的障碍物挪开再导航](../wiki/entities/paper-messynav.md) — VLM 先判可供性，再交给 Nav2 与机械臂；论文真机 10/15，对照纯规划 6/15，夜间离线结果反而退步。
- 关键词：[3D-IC](../wiki/entities/paper-3d-ic-joint-navigation-manipulation-planning.md)、[REALM](../wiki/entities/paper-realm-last-3-meter-vln-grounding.md)、[Loco-Manipulation 纵深路线](depth-loco-manipulation.md)

**方向 D：导航世界模型与新载体**
- 用 WAM 联合预测未来观测与动作；空中 VLN 等新设定
- [VLN-AR：机载分层空中视觉–语言导航](../wiki/entities/paper-vln-ar-aerial-navigation.md) — Stage 5 空中载体工程对照：2 Hz 高层语义与 >200 Hz 几何轨迹专家异步分层、3DGS + GRPO、记忆式长任务；Jetson Orin NX 机载 91/101 次真实飞行任务成功，官方代码尚未开放
- [NaviWAM](../wiki/entities/paper-naviwam.md) — 共享双流 MMDiT 耦合轨迹预测与 DINOv2 patch 网格下一帧预测，免动作标注借互联网/目标场地视频离线适配（RxR-CE 63.6%/52.5%）。
- 关键词：[OpenNWM（潜动作预训练的导航世界模型）](../wiki/entities/paper-opennwm.md)、[NavWAM](../wiki/entities/paper-navwam-goal-conditioned-visual-navigation-wam.md)、[WorldVLN](../wiki/entities/paper-worldvln-aerial-vln-wam.md)、[AerialWAM](../wiki/entities/paper-aerialwam.md)（语义对象搜索与主动终止，缺公开实现）、[WAMderer](../wiki/entities/paper-wamderer.md)（像素对齐相机射线联合生成走行视频与相机轨迹，`cvlab-kaist/WAMderer` 已开源）、[PanoWorld（真实世界全景可控生成）](../wiki/entities/paper-panoworld-real-world-panoramic-generation.md)、[社会导航](../wiki/entities/paper-notebook-learning-social-navigation-from-positive-and-neg.md)、[iCrowdNav](../wiki/entities/paper-icrowdnav.md)、[SPLC](../wiki/entities/paper-splc.md)、[CommNav](../wiki/entities/paper-commnav.md)

**方向 E：户外社会与交通情境导航**
- [MOSU2：可检索局部地图 + 按需两阶段 VLM 导航](../wiki/entities/paper-mosu2.md) — GPS 子目标、LiDAR+SAM3 物理可通行候选先筛选，再查询车辆/行人位置速度处理路口、礼让和临时施工；与 Stage 4 按语言指令导航的 VLN 区分，注意 3.83 s 平均云端决策延迟。

**方向 F：辅助导航与语音解释**
- [Go2 导盲语音解释](../wiki/entities/paper-navigation-explainability-assistive-robots.md) — 区分规划、实际执行与播报；12 人走廊实验测主观信任和满意度，不能作为导盲安全证据。

---

## 快速入口汇总

| 阶段 | 核心问题 | 知识页入口 |
|------|---------|-----------|
| Stage 0 | 导航栈分层 | [导航·SLAM·自动驾驶开源栈总览](../wiki/overview/navigation-slam-autonomy-stack.md) |
| Stage 1 | SLAM 与状态估计 | [LiDAR / LIO / VIO 选型对比](../wiki/comparisons/lidar-slam-lio-vio-selection.md) |
| Stage 2 | 经典导航栈 | [Navigation2（Nav2）](../wiki/entities/navigation2.md) |
| Stage 3 | 学习型导航 | [分层四足导航栈](../wiki/concepts/hierarchical-quadruped-navigation-stack.md) |
| Stage 4 | VLN 主线 | [视觉–语言导航（VLN）](../wiki/tasks/vision-language-navigation.md) |
| Stage 5 | 进阶方向 | [3D-IC](../wiki/entities/paper-3d-ic-joint-navigation-manipulation-planning.md) |

- [RT-AGV：运输巡检全栈](../wiki/entities/rt-agv.md) — 任务编排、ROS导航到STM32轮速闭环。

## 和其他页面的关系

- 完整成长路线参考：[主路线：运动控制 → 物理智能全栈成长路线](motion-control.md)
- 相关纵深路线（按主题邻近，完整目录见 [路线总览](motion-control.md#depth-optional-index)）：
  - [感知越障](depth-perceptive-locomotion.md) — 腿式平台上「往哪迈」与「往哪走」的交界
  - [VLA](depth-vla.md) — 导航 VLA / VLN 的模型侧展开
  - [Loco-Manipulation](depth-loco-manipulation.md) — 到点之后还要动手
  - [WAM](depth-wam.md) — 出动作前预知场景如何变
  - [AI 竞速赛车](depth-car-racing.md) — 赛道化极端抓地/漂移控制与轮胎摩擦极限展开
  - [AI 竞速无人机](depth-drone-racing.md) — 高速机载视觉门框估计与 5g 级三维时间最优穿障展开

## 参考来源

- [导航·SLAM·自动驾驶开源栈总览](../wiki/overview/navigation-slam-autonomy-stack.md) 与 [VLN 10 篇论文技术地图](../wiki/overview/vln-10-papers-technology-map.md)
- "On the Representation and Estimation of Spatial Uncertainty" (Smith & Cheeseman, 1986) — 概率 SLAM 起点
- "Vision-and-Language Navigation: Interpreting Visually-Grounded Navigation Instructions in Real Environments" (Anderson et al., 2018) — R2R 任务确立
- "NaVILA: Legged Robot Vision-Language-Action Model for Navigation" (2024) — 腿式导航 VLA 代表
