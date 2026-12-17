---

type: overview
tags: [navigation, slam, ros2, autoware, lidar, vio, mobile-robot, autonomous-driving, openloong]
status: complete
updated: 2026-12-11
related:
  - ../concepts/embodied-perception-six-spatial-representations.md
  - ./autonomous-driving-core-algorithms-series.md
  - ../entities/python-robotics.md
  - ../entities/navigation2.md
  - ../entities/slam-toolbox.md
  - ../entities/cartographer.md
  - ../entities/fast-lio.md
  - ../entities/lio-sam.md
  - ../entities/point-lio-unilidar.md
  - ../entities/autonomy-stack-go2.md
  - ../entities/grove-g1.md
  - ../entities/dualmap.md
  - ../entities/ovo-semantic-mapping.md
  - ../entities/ov-sam3d.md
  - ../queries/go2-3d-semantic-mapping-sam-pipeline.md
  - ../entities/orb-slam3.md
  - ../entities/paper-panolog-ggps.md
  - ../entities/paper-gaussian-lic2.md
  - ../entities/paper-glob3r.md
  - ../entities/paper-vnt-pa.md
  - ../entities/paper-slamformer-infinity.md
  - ../entities/paper-occanyscene.md
  - ../entities/paper-vs-graphs-visual-slam-scene-graph.md
  - ../entities/paper-functional-slam.md
  - ../methods/lingbot-map.md
  - ../entities/vins-fusion.md
  - ../entities/open-vins.md
  - ../entities/rtabmap.md
  - ../entities/autoware.md
  - ../entities/isaac-ros-visual-slam.md
  - ../entities/paper-cuvslam.md
  - ../entities/isaac-ros-nvblox.md
  - ../entities/rustgis.md
  - ../entities/openloong-dyn-control.md
  - ../entities/lerobot.md
  - ../entities/paper-openvla.md
  - ../entities/mushr.md
  - ../entities/oomwoo.md
  - ../entities/aeris-10-plfm-radar.md
  - ../entities/rhino-auto.md
  - ../entities/paper-icrowdnav.md
  - ../entities/paper-splc.md
  - ../entities/paper-humembr.md
  - ../entities/paper-offroad-global-nav.md
  - ../comparisons/lidar-slam-lio-vio-selection.md
  - ../concepts/ros2-basics.md
  - ../methods/vla.md
  - ../tasks/vision-language-navigation.md
sources:
  - ../../sources/repos/python_robotics.md
  - ../../sources/repos/navigation_slam_autonomy_stack_catalog.md
  - ../../sources/blogs/wechat_shenlan_ai_ad_slam_hdmap.md
  - ../../sources/blogs/wechat_shenlan_ai_ad_planning_control.md
  - ../../sources/repos/navigation2.md
  - ../../sources/repos/slam_toolbox.md
  - ../../sources/repos/cartographer.md
  - ../../sources/repos/fast_lio.md
  - ../../sources/repos/autoware.md
  - ../../sources/repos/isaac_ros_visual_slam.md
  - ../../sources/repos/cuvslam.md
  - ../../sources/papers/cuvslam_arxiv_2506_04359.md
  - ../../sources/sites/nvidia-cuvslam.md
  - ../../sources/repos/isaac_ros_nvblox.md
  - ../../sources/repos/plfm_radar.md
  - ../../sources/repos/oomwoo.md
  - ../../sources/papers/offroad_global_nav_arxiv_2607_23743.md
  - ../../sources/repos/osiris-ai.md
  - ../../sources/repos/rustgis.md
  - ../../sources/sites/rustgis-app.md
  - ../../sources/papers/vnt-pa_arxiv_2609_21212.md
original:
  - ../../sources/papers/navigation2_marathon2_reading_arxiv_2003_00368.md
summary: "移动机器人导航与 SLAM 开源栈总览：Nav2 + 2D SLAM、LiDAR/VIO 里程计、Autoware 自动驾驶、Isaac ROS 加速感知建图，并与 OpenLoong 动力学、LeRobot/OpenVLA 具身学习对照分层选型。"
---

# 导航·SLAM·自动驾驶开源栈总览

> **本页回答：** 做地面移动机器人或低速自动驾驶时，**Nav2、slam_toolbox、Cartographer、FAST-LIO、VINS、Autoware、Isaac ROS** 各在什么层？如何与仓库主线的 **腿式/人形控制**、**VLA 操作** 区分而不混栈？

## 一句话总结

**ROS 2 导航闭环** 以 [Navigation2](../entities/navigation2.md) 为中枢，上游接 **2D SLAM**（[slam_toolbox](https://github.com/SteveMacenski/slam_toolbox)、[Cartographer](https://github.com/cartographer-project/cartographer)）或 **3D 定位**（[FAST-LIO](https://github.com/hku-mars/FAST_LIO)、[LIO-SAM](https://github.com/TixiaoShan/LIO-SAM) 等，见 [LiDAR/VIO 选型](../comparisons/lidar-slam-lio-vio-selection.md)）；**乘用车级全栈** 走 [Autoware](../entities/autoware.md)；**Jetson + GPU 感知建图** 用 [Isaac ROS Visual SLAM](../entities/isaac-ros-visual-slam.md) + [nvblox](../entities/isaac-ros-nvblox.md)。**人形全身 MPC/WBC** 不属于本栈，见 [OpenLoong-Dyn-Control](https://github.com/loongOpen/OpenLoong-Dyn-Control) 与 [OpenLoong](../entities/openloong.md)。

## 一句话定义

本页是移动机器人 **「定位—建图—规划—控制」开源栈的分层选型总览**：以 Nav2 为导航中枢，向上游接 2D/3D SLAM 与 VIO，向旁侧对照 Autoware、Isaac ROS 与腿式/人形主线。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| SLAM | Simultaneous Localization and Mapping | 同步定位与建图 |
| ROS 2 | Robot Operating System 2 | 导航与系统集成常用中间件 |
| LiDAR | Light Detection and Ranging | 2D/3D 激光 SLAM 主传感器 |
| MPC | Model Predictive Control | 局部路径/轨迹跟踪优化 |
| VLA | Vision-Language-Action | 语义导航与端到端驾驶新路线 |

## 为什么重要

- 仓库主线以 **腿式/人形运控与模仿学习** 为主，但 **移动底盘、AMR、低速无人车** 仍依赖成熟的 **定位—建图—规划** 栈；与 [VLN](../tasks/vision-language-navigation.md) 共享「感知—决策—执行」分层思想，**执行层接口不同**（`cmd_vel` / Ackermann vs 关节力矩）。
- 21 仓覆盖从 **教学小车 MuSHR** 到 **Autoware Universe** 的完整谱系；常见错误：用 ORB-SLAM3 直接驱动 Nav2 而无坐标系/频率对齐，或把 FAST-LIO 当全局规划器。
- [LeRobot](../entities/lerobot.md) / [OpenVLA](../entities/paper-openvla.md) 解决 **操作与策略**，不替代 Nav2；二者常在「同一机器人」上 **分层共存**（导航栈 + 机械臂 VLA）。
- **[PythonRobotics](../entities/python-robotics.md)** 提供 **算法层入门**（EKF、A*、RRT*、DWA、Stanley/MPC 等可运行 Python 示例），与 Nav2 **互补而非替代**：先建立直觉，再读 ROS 2 工程集成。
- **[RustGIS](../entities/rustgis.md)** 可辅助浏览、分析和制图地理参考环境/地形数据，属于离线数据处理与可视化层；它不提供 SLAM、ROS 2 定位或导航运行时。
- **[DimOS（Dimensional）](../entities/dimensionalos-dimos.md)** 提供 **ROS-optional** 的 Python 导航 + **MCP agent** 蓝图（Unitree Go2/G1 等），默认 LCM 连模块流；适合快速验证「SLAM + 自然语言控车」而不先搭完整 ROS 2 工作空间。
- **[Language-to-Navigation-Goals](../entities/paper-language-to-navigation-goals-rgbd.md)**（arXiv:2607.13624）展示 **ROS 2 + 远程 VLM bbox + RGB-D 投影 → Nav2** 的轻量语义导航分层实现（TurtleBot3 / Go2；代码待接收后开源）。

## 流程总览

```mermaid
flowchart TB
  subgraph sense["感知 / 状态估计"]
    LIO["FAST-LIO / LIO-SAM\n3D 里程计"]
    VIO["VINS / ORB-SLAM3 / OpenVINS\n视觉惯性"]
    SLAM2D["slam_toolbox / Cartographer\n2D 地图"]
    ISAAC["Isaac ROS\ncuVSLAM + nvblox TSDF"]
  end
  subgraph map["地图 / 代价"]
    MAP2D["2D occupancy"]
    ESDF["3D ESDF / costmap"]
  end
  subgraph nav["规划与控制"]
    NAV2["Nav2\nBT + planner + controller"]
    AUTO["Autoware\n感知-预测-规划-控制"]
  end
  subgraph plat["平台"]
    AMR["差速 / 全向 AMR"]
    CAR["乘用车 / 园区车"]
    EDU["MuSHR 教学车"]
  end

  LIO --> ESDF
  VIO --> MAP2D
  SLAM2D --> MAP2D
  ISAAC --> ESDF
  MAP2D --> NAV2
  ESDF --> NAV2
  NAV2 --> AMR
  NAV2 --> EDU
  AUTO --> CAR
  sense -.-> AUTO
```

## 分层选型表

| 需求 | 优先选型 | 备选 | 避免 |
|------|----------|------|------|
| ROS 2 标准室内 AMR 导航 | Nav2 + slam_toolbox | Cartographer + AMCL | 无地图直接 DWB 调参 |
| 大规模 / lifelong 2D 地图 | slam_toolbox | Cartographer | 把 3D LIO 当地图服务器却不降维 |
| 3D 激光高频里程计 | FAST-LIO | LIO-SAM | 期望内置全局语义地图 |
| 因子图 + GPS 融合室外 | LIO-SAM | hdl_graph_slam | 室内稀疏特征硬上 GPS |
| 地面车辆 3D 激光 SLAM | LeGO-LOAM | FAST-LIO | 无人机空中场景硬用地面假设 |
| 视觉惯性无人机/手持 | VINS-Fusion | ORB-SLAM3 | 忽略 IMU 标定 |
| 研究向 VIO 滤波器 | OpenVINS | VINS-Fusion | 与 Nav2 无 ROS 封装时裸跑 |
| RGB-D 一体建图导航 | RTAB-Map | — | 与高动态场景无 motion compensation |
| 开源 L4 全栈 | Autoware | — | 用 Nav2 插件冒充感知预测 |
| Jetson 视觉 SLAM + 3D 避障 | Isaac ROS VSLAM + nvblox | — | x86 无 GPU 强上 nvblox |
| 算法预习 / 无 ROS 环境 | PythonRobotics | MuSHR 课程 | 直接上 Autoware 却不理解 DWA/A* |
| 导航课 / 非完整小车 | MuSHR | TurtleBot3（既有资料） | 当人形 WBC 教程 |
| 机械臂抓取策略 | LeRobot / OpenVLA | — | 用 Nav2 输出关节力矩 |
| 开源相控阵雷达 / 主动测距原型 | [AERIS-10](../entities/aeris-10-plfm-radar.md) | 商用毫米波雷达模组 | 无 ROS 驱动时直接接 Nav2；或当稠密 LiDAR SLAM 用 |

## 各层角色摘要

### ROS 2 导航层

- **[Navigation2](../entities/navigation2.md)**：行为树导航器、全局/局部规划器插件（NavFn、Smac、DWB/RPP 等）、代价地图、恢复行为。
- **[MuSHR](../entities/mushr.md)**：低成本阿克曼平台 + 课程式 ROS 导航实验。
- **[OOMWOO](../entities/oomwoo.md)**：开源家用扫地机器人整机（Gazebo + slam_toolbox + Nav2；仿真与安装已开源，硬件早期）。

- **[VNT-PA（Visual Navigation Transformer with Pose Attention）](../entities/paper-vnt-pa.md)**：宾夕法尼亚大学的**已探索环境 PointGoal** 研究路线，以历史深度关键帧的平面位姿作 Pose RoPE，直接注意力规划（HM3D SR 93.3% / SPL 90.4%）。**不生成 Nav2 占据代价地图、仍依赖定位，也未验证真实 ROS2 导航替代**；官方训练/评估代码已开源。

### 2D SLAM

- **[SLAM Toolbox](../entities/slam-toolbox.md)**：Karto 后端、序列化大地图、定位/建图模式切换；Nav2 社区常用搭档。
- **[Cartographer](../entities/cartographer.md)**：子图 + scan matching + 位姿图；2D/3D 均可，ROS 封装成熟。

### 3D LiDAR 与图优化

- **[FAST-LIO](../entities/fast-lio.md)**：ikd-Tree + 迭代 ESKF，强调 **速度** 与鲁棒性。
- **[LIO-SAM](../entities/lio-sam.md)**：GTSAM 因子图，易接 **GPS** 与回环。
- **[point_lio_unilidar](../entities/point-lio-unilidar.md)**：宇树 **GO2 / L1·L2** 几何建图首选开源基线（Point-LIO 适配）；运动重影优先查时间同步与外参，再叠语义——见 [GO2 三维语义建图 Query](../queries/go2-3d-semantic-mapping-sam-pipeline.md)。CMU 全栈几何导航：[autonomy_stack_go2](../entities/autonomy-stack-go2.md)。**G1 人形** ROS 2 导航+操作全栈：[Grove-G1](../entities/grove-g1.md)（SLAM Toolbox + Nav2 + MoveIt + BT）。在线语义候选：[DualMap](../entities/dualmap.md)、[OVO](../entities/ovo-semantic-mapping.md)；离线：[OV-SAM3D](../entities/ov-sam3d.md)。
- **[LeGO-LOAM](../entities/lego-loam.md)**：地面分割与地面优化，适合 **起伏地形**。
- **[hdl_graph_slam](../entities/hdl-graph-slam.md)**：NDT 前端 + g2o，偏 **室外大场景**。
- **[Voxgraph](../entities/voxgraph.md)**：Voxblox TSDF 子图对齐，多会话建图。

### 视觉 / VIO

- **[ORB-SLAM3](../entities/orb-slam3.md)**：多地图、视觉/视觉-惯性；研究基准强，工程需自行对接 ROS 2。
- **[vS-Graphs](../entities/paper-vs-graphs-visual-slam-scene-graph.md)**：ORB-SLAM3 扩展，在线构建可优化 **3D 场景图**（墙/房间/楼层），适合需要 **布局级语义** 的室内 RGB-D SLAM 研究。
- **[Functional-SLAM](../entities/paper-functional-slam.md)**：MASt3R-SLAM 扩展，**在线维护功能 3D 场景图**（物体 O、交互单元 U、功能边），RAM++/DeepSeek/SAM3 开放词汇感知 + 功能拓扑辅助回环；CoRL 2026，**代码与 HF 评测数据已开源**。
- **[DeWorldSG](../entities/paper-deworldsg.md)**：RGB-D 增量 **3D 语义场景图**（深度感知 3D 高斯节点 + V-JEPA 2 关系先验）；ECCV 2026，3DSSG/ReplicaSSG SoTA；**项目页 Code 仍为 Coming Soon**。
- **[VINS-Fusion](../entities/vins-fusion.md)**：优化式多传感器；支持 GPS 全局融合。
- **[OpenVINS](../entities/open-vins.md)**：MSCKF 系，便于 **算法对比实验**。
- **[OpenVSLAM](../entities/openvslam.md)** → 社区多迁移至 **stella_vslam** 分支维护。
- **[Kimera](../entities/kimera.md)**：Kimera-VIO + RPGO + Semantics 模块化 **语义 SLAM**。
- **[RTAB-Map](../entities/rtabmap.md)**：RGB-D/激光多模态建图与记忆管理。
- **[LingBot-Map](../methods/lingbot-map.md)**：流式前馈 3D 几何基础模型（在线位姿/稠密几何）；非经典特征 SLAM，可作视觉几何上游。
- **[Glob3R](../entities/paper-glob3r.md)**：基础模型引导的**离线全局 SfM**（dense warp tracks → 运动平均 + BA）；适合事后高精度建图/渲染，推理代码截至 2026-07-21 仍为占位仓。
- **[Wid3R](../entities/paper-wid3r.md)**：相机模型条件化的**宽 FoV 前馈重建**（鱼眼/360 原生输入，无需去畸变）；Pi3 初始化，Gradio 推理已开源（ECCV 2026）。
- **[SLAMFormer-∞](../entities/paper-slamformer-infinity.md)**：memory-conditioned **无界 dense mono SLAM Transformer**（frontend + PGGO 联合位姿/pointmap）；KITTI/Waymo 长程对照 VGGT-Long；官方仓截至 2026-08-08 仍为占位。
- **[UniSim-SLAM](../entities/paper-unisim-slam.md)**：两视图低延迟前端 + 多视图子图后端，在 **统一 Sim(3) 多层因子图** 上联合优化关键帧与子图位姿；TUM RGB-D / 7-Scenes **无标定** SOTA（ECCV 2026）；官方仓截至 2026-09-11 仍为占位（`coming soon`）。
- **[PanoLOG / G²PS](../entities/paper-panolog-ggps.md)**：ERP **全景户外大规模 3DGS**（天空球 + DAP 深度 + 几何/梯度划分）；训练代码已开源，服务 novel-view / 数字孪生资产而非实时定位。
- **[PanoGS-SLAM](../entities/paper-panogs-slam.md)**：首个 **球面域 3DGS 全景稠密 SLAM**（\(L_{pano}\) 面积一致光度 + DGIS 深度引导插入）；PALVIO / SynPano 轨迹与渲染优于 MonoGS 等 GS 基线，前端 **15 iter** 收敛；**代码待发布**（arXiv:2609.17387）。
- **[Gaussian-LIC2](../entities/paper-gaussian-lic2.md)**：实时 **LiDAR-Inertial-Camera 3DGS-SLAM**（连续时间里程计 + 深度补全初始化 + LiDAR 深度监督）；兼顾 **RGB/深度 NVS 与几何精度**，代码已开源；自采 out-of-sequence 评测集待发布。
- **[i3dGS](../entities/paper-i3dgs-immediate-3dgs-unordered.md)**：乱序 **RGB 照片流** 的 **即时 3DGS 重建 + 全局回环**（VPR + 共视性图 + 渐进层级，SIGGRAPH 2026）；GraphDeco 官方代码已开源（研究许可）；更贴近 **捕获时 splat 反馈** 而非 LIC 里程计。

### 主动雷达（补充，非 ROS 原生）

- **[AERIS-10（PLFM_RADAR）](../entities/aeris-10-plfm-radar.md)**：开源 **10.5 GHz** 脉冲 LFM **相控阵**（3 km / 20 km 双版本），FPGA 脉冲压缩 + CFAR，Python 地图 GUI；面向 **无人机/野外主动测距** 实验。与 LiDAR SLAM **互补**：擅长远距离动目标与全天候测距，**不提供** 现成 `sensor_msgs`/Nav2 插件，接入本栈需自建驱动与时间同步。

### 自动驾驶与 NVIDIA 栈

- **算法词典（微信策展）：** [《自动驾驶核心算法盘点》专栏技术地图](./autonomous-driving-core-algorithms-series.md) 串起 ORB-SLAM2 / LOAM / LIO-SAM、MapTR 在线向量地图与 Hybrid A*/EM/LQR/MPC 等经典锚点，便于对照本页开源栈分层。
- **[Autoware](../entities/autoware.md)**：Autoware Core/Universe 组件化，面向 **道路场景**。
- **车规大算力 SoC（对照）：** 乘用车域控除 x86/Jetson 外，亦有 **>500 TOPS** 级 **ASIL-D** 芯片路线（如 [辉羲智能光至 R1](../entities/rhino-auto.md) 的 **RINA 无图城区方案** 叙事）；与 ROS 2 移动栈接口层不同，但同属 **感知–规划边缘算力** 选型语境。
- **[cuVSLAM](../entities/paper-cuvslam.md)**（arXiv:2506.04359）：NVIDIA **CUDA VSLAM 库**（1–32 相机、PyCuVSLAM wheel）；ROS 2 封装见 **[Isaac ROS Visual SLAM](../entities/isaac-ros-visual-slam.md)**，建图侧 **[nvblox](../entities/isaac-ros-nvblox.md)** 与 Nav2 **3D costmap** 衔接。

### 与本站其它主线

| 子系统 | 本页栈 | 腿式/人形主线 |
|--------|--------|----------------|
| 状态估计 | 位姿 + 地图 | 浮基 + 接触 + 关节 |
| 规划输出 | `cmd_vel` / 轨迹 | 足端/质心/关节参考 |
| 学习 | VLA/IL 操作；**仿真 benchmark 与 ROS 2 社交导航栈**见 [Arena-Rosnav](../entities/arena-rosnav.md)（多后端 + 社交指标，**已开源**）；学习型局部社交导航见 [LegNav/CALF](../entities/paper-legnav-calf.md)（踝高 2D LiDAR 腿特征 + JAX RL，**已开源**）、[iCrowdNav](../entities/paper-icrowdnav.md)（BEV+姿态意图，非 Nav2 替代）与 [SPLC](../entities/paper-splc.md)（自动社交偏好 + Offline RL）；主动问路找人见 [CommNav](../entities/paper-commnav.md)（Habitat 3.0c + COMM）；人中心例行找人见 [HUMEMBR](../entities/paper-humembr.md)（Spot GraphNav + LLM 记忆检索） | RL locomotion / tracking |
| 代表仓 | Nav2、FAST-LIO | [OpenLoong-Dyn-Control](../entities/openloong-dyn-control.md)、[legged_gym](https://github.com/leggedrobotics/legged_gym) |

## 常见误区

- **把 SLAM 当规划器**：SLAM 只提供 **位姿与地图**；路径跟踪仍在 Nav2 controller 或 Autoware 控制模块。
- **2D / 3D 混用不投影**：3D LIO 输出需 **投影或切片** 才能喂给经典 2D costmap，或使用 nvblox 等 3D 代价源。
- **OpenVLA 与 Nav2 二选一**：VLA 管 **操作空间**；底盘导航仍常需 Nav2，除非端到端策略直接输出底盘速度且已安全验证。
- **把全球情报图层当成本体定位地图**：[OSIRIS](../entities/osiris-global-osint.md) 汇聚公开地理信息，可作全局情境可视化参考；它不提供机器人 SLAM 位姿或可直接交给 Nav2 的局部代价地图。

## 工程实践

以下要点取自 Navigation2 原论文（[The Marathon 2](../../sources/papers/navigation2_marathon2_reading_arxiv_2003_00368.md)，arXiv:2003.00368）及本页既有选型：

- **架构接口：** Nav2 由行为树导航器 + planner/controller/recovery 任务服务器组成，算法以运行时插件加载；各服务器为 ROS 2 生命周期节点，保证确定性启动/关闭。上游 SLAM/定位只需按 TF 标准提供 `map→odom→base` 与代价地图输入。
- **恢复行为顺序：** 按保守到激进排列（清代价地图 → 原地旋转 → 等待）；论文实验中 4.3 次/英里的恢复主要来自拥挤无路径与长走廊 AMCL 置信度下降，说明恢复触发不等于失败。
- **传感器与代价地图：** 多线/稀疏/远距传感器优先用带时间衰减的 STVL 类 3D 体素层，而非纯射线投射；与本页「3D LIO 需投影再喂 2D costmap」的误区一致。
- **长时验证参考：** 论文以 2 台差速机器人、限速 0.45 m/s 跑 37.4 英里无碰撞、无急停，可作为 AMR 长时稳定性的基线参照（推断：该数据为 2020 年、低速、差速平台，不能直接外推到高速或车型）。

## 局限

- 本页是 **选型地图而非基准评测**：各栈的精度/实时性数字应回到各实体页与原论文，不同栈之间无统一测试条件。
- 原论文的 A* 规划不为非圆形非完整约束机器人给出可行路径，实验也未使用显式动态障碍检测与预测（§VI）；现行 Nav2 版本已有后续规划器，需查官方文档确认（本归档未核对）。
- 本页涉及的论文/仓库多处标注「代码待发布」或「占位仓」，时效性强，应以对应实体页的最新状态为准。
- 腿式/人形全身控制、VLA 操作不在本栈范围，仅作对照。

## 参考来源

- [VNT-PA 原论文通读（arXiv:2609.21212）](../../sources/papers/vnt-pa_arxiv_2609_21212.md)
- [Navigation2 原论文通读：The Marathon 2](../../sources/papers/navigation2_marathon2_reading_arxiv_2003_00368.md)
- [sources/repos/navigation_slam_autonomy_stack_catalog.md](../../sources/repos/navigation_slam_autonomy_stack_catalog.md)
- 本页所列各 `sources/repos/*.md` 条目
- [深蓝AI：SLAM与高精地图篇](../../sources/blogs/wechat_shenlan_ai_ad_slam_hdmap.md)
- [深蓝AI：规划与控制篇](../../sources/blogs/wechat_shenlan_ai_ad_planning_control.md)

## 关联页面

- [具身感知六种空间表征](../concepts/embodied-perception-six-spatial-representations.md) — 点云 / 占据 / TSDF·ESDF / 语义 / 隐式的层级边界（选型前先对齐「回答什么问题」）
- [《自动驾驶核心算法盘点》专栏技术地图](./autonomous-driving-core-algorithms-series.md) — 感知/规控/SLAM/跟踪预测经典算法索引
- [PythonRobotics](../entities/python-robotics.md) — 自主导航算法入门代码与教材
- [A\*](../methods/a-star.md) / [DWA](../methods/dwa.md) / [里程计–激光融合](../methods/lidar-odometry-fusion.md) — 课程常用独立算法节点
- [自主探索](../tasks/autonomous-exploration.md) · [TARE](../entities/tare-planner.md) · [FAR](../entities/far-planner.md)
- [人形系统课程策展](../entities/humanoid-system-curriculum.md) — Ch3–5 导航/探索映射
- [LiDAR / LIO / VIO 选型对比](../comparisons/lidar-slam-lio-vio-selection.md)
- [Navigation2](../entities/navigation2.md)
- [VNT-PA](../entities/paper-vnt-pa.md) — 位姿索引深度记忆 + 学习式规划，对照显式地图和 A*
- [OOMWOO](../entities/oomwoo.md) — 开源家用扫地机整机（Nav2 应用入口）
- [Autoware](../entities/autoware.md)
- [ROS 2 基础](../concepts/ros2-basics.md)
- [VLA 方法](../methods/vla.md)
- [LingBot-Map](../methods/lingbot-map.md) — 流式前馈视觉几何
- [Glob3R](../entities/paper-glob3r.md) — 全局 SfM + 3D 基础模型（离线精炼）
- [Wid3R](../entities/paper-wid3r.md) — 宽 FoV 前馈 3D 重建（鱼眼/360）
- [SLAMFormer-∞](../entities/paper-slamformer-infinity.md) — 无界 dense mono SLAM Transformer（占位仓）
- [Functional-SLAM](../entities/paper-functional-slam.md) — 在线功能场景图 SLAM（CoRL 2026；已开源）
- [OccAnyScene](../entities/paper-occanyscene.md) — 跨室内外视觉语义占据（像素视锥高斯；代码待发布）
- [PanoLOG / G²PS](../entities/paper-panolog-ggps.md) — 全景户外 3DGS 重建（novel-view 资产）
- [Arena-Rosnav](../entities/arena-rosnav.md) — ROS 2 社交导航仿真与 benchmark（RSS 2025 / Arena 5.0；**已开源**）
- [LegNav/CALF](../entities/paper-legnav-calf.md) — 踝高 LiDAR 腿部社交导航 CALF+RL（arXiv:2607.27922；**已开源**）
- [iCrowdNav](../entities/paper-icrowdnav.md) — 视觉人群导航 DRL（局部社交层对照；MIT 已开源 `drl_policy/`，USD/权重未随仓）
- [SPLC](../entities/paper-splc.md) — 自动社交偏好奖励 + Offline RL 人群导航（代码 coming soon）
- [CommNav](../entities/paper-commnav.md) — 主动向路人打听目标位置（Habitat 3.0c；MIT v1.0.0 源码与权重已开源）
- [HUMEMBR](../entities/paper-humembr.md) — 人中心长时程记忆 + PersonEQA；Spot GraphNav 高层路点（非替代经典栈）
- [Off-Road Global Nav](../entities/paper-offroad-global-nav.md) — 越野开销地理学习 costmap + A\* LRP；局部仍走 MPPI（数据已开源，训练代码待发布）
- [RTNav](../entities/paper-rtnav.md) — 30 Hz 墙钟实时评测零样本 ObjectNav，异步感知/建图/规划/按需 VLM 推理减少延迟损失

## 推荐继续阅读

- [PythonRobotics 在线教材](https://atsushisakai.github.io/PythonRobotics/)（算法入门）
- [Nav2 官方文档](https://docs.nav2.org/)
- [Autoware 文档](https://autowarefoundation.github.io/autoware-documentation/)
- [Isaac ROS](https://nvidia-isaac-ros.github.io/)


## 扩展阅读：三维视觉与神经重建

- [视觉感知与三维重建研究地图](./vision-3d-perception-reconstruction.md) — 跨 VIO/LIO、点云检测、深度、结构光、NeRF 与 3DGS 的原始研究导航（全批次精读未完成）。

## 有界缓存与长期关键帧地图

- [KV-SLAM](../entities/paper-kv-slam.md) 用全局历史视角按需重建局部缓存，覆盖同次建图的重访定位；作者在单 RTX 4090 上报告 7-Scenes 34.9 FPS、KITTI 8.0 FPS。
