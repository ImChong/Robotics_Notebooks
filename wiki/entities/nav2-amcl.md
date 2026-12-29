---
type: entity
project_id: nav2-amcl
project: https://docs.nav2.org/rolling/configuration_and_development/configuration_guide/others/configuring_amcl/
code: https://github.com/ros-navigation/navigation2/tree/1c68c212db01f9f75fcb8263a0fbb5dfa711bdea/nav2_amcl
code_scope: nav2_amcl
project_distinction: "Nav2 中的 2D 地图定位包，仅讲 AMCL 算法与运行接口，不重复 Nav2 整体导航框架。"
tags: [repo, ros2, navigation, nav2, localization, lidar, particle-filter]
status: complete
updated: 2026-12-29
summary: "Nav2 AMCL 使用已知 2D 栅格、里程计和激光扫描，KLD 动态重采样位姿粒子，发布地图系位姿及 map→odom；以 Humble 1.1.18 固定源码区分理论、默认参数与恢复边界。"
original:
  - ../../sources/repos/nav2-amcl-humble.md
  - ../../sources/sites/nav2-amcl-configuration.md
sources:
  - ../../sources/repos/nav2-amcl-humble.md
  - ../../sources/sites/nav2-amcl-configuration.md
  - ../../sources/papers/mcl-fox-aaai-1999.md
  - ../../sources/papers/kld-sampling-fox-nips-2001.md
  - ../../sources/papers/robust-mcl-thrun-ai-2001.md
related:
  - ../methods/lidar-odometry-fusion.md
  - ../methods/robot-state-estimation-workflow.md
  - ./navigation2.md
  - ./paper-mcl-1999.md
  - ./paper-kld-sampling-2001.md
  - ./paper-robust-mcl-2001.md
---

# Nav2 AMCL · Adaptive Monte Carlo Localization（自适应蒙特卡洛定位）

## 一句话定义

机器人已经有地图时，AMCL 以粒子群表示二维位置和朝向的多个可能解，用 odom 相对运动预测，用激光扫描与地图匹配纠正漂移，通过 KLD 采样自适应粒子数，输出地图坐标系位姿和 map→odom 变换。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| AMCL | Adaptive Monte Carlo Localization | 自适应蒙特卡洛定位 |
| MCL | Monte Carlo Localization | 基于粒子的地图定位 |
| PF | Particle Filter | 粒子滤波 |
| KLD | Kullback–Leibler Divergence | 离散后验的采样近似误差度量 |
| TF | Transform | ROS 2 坐标变换树 |
| QoS | Quality of Service | ROS 2 消息可靠性与历史策略 |
| SLAM | Simultaneous Localization and Mapping | 同步定位与建图，与已有地图定位区分 |

## 为什么重要

已知地图中，里程计连续但会漂移；激光观测能约束路径累计偏差，但重复走廊、动态行人或遮挡可能造成多解。粒子群可保留多个候选。AMCL 和里程计各自负责不同的坐标变换：AMCL 纠正地图系全局漂移，局部里程计保持连续供控制器使用。

## 核心信息

| 项目 | 核查值 |
|---|---|
| 维护方 | ROS Navigation2 社区；原 Player AMCL 派生 |
| 固定源码 | Humble Nav2 tag 1.1.18，commit `1c68c212db01f9f75fcb8263a0fbb5dfa711bdea` |
| 输入 | `map` (nav_msgs/msg/OccupancyGrid)、`scan` (sensor_msgs/msg/LaserScan)、scan 时间戳处 odom→base 及 base→laser TF、`initialpose` (geometry_msgs/msg/PoseWithCovarianceStamped) 或初始化服务 |
| 输出 | `amcl_pose` 地图系位姿与协方差、`particle_cloud` (nav2_msgs/msg/ParticleCloud)、map→odom TF（可关闭） |
| 状态 | planar $x,y,\theta$，不是直接消费 IMU 或 /odom 消息，没有 6D SLAM 建图功能 |
| 代码许可 | nav2_amcl LGPL-2.1-or-later，bringup 文件 Apache-2.0 |
| 验证 | 固定源码及配置文档精读、公式/接口静态核对，未运行 ROS2、rosbag、仿真或真机 |

## 核心原理

### 1. 贝叶斯预测和观测校正

每个粒子含 $(x,y,\theta,w)$。由里程计相对运动 $u_t$ 采样 $p(x_t\mid x_{t-1},u_t)$，再依观测似然乘旧权重及归一化。粒子重采样不同于把每帧激光直接算出一个唯一最优位姿，常规 MCL 允许不同的候选同时存在。初始化先验可为 RViz 2D Pose Estimate 的高斯或全图自由空间分布。

```mermaid
flowchart TD
  M["静态占据栅格 map"] --> L["激光模型计算粒子似然"]
  S["二维激光 scan"] --> L
  O["scan 时间戳 odom→base 与 base→laser"] --> P["带噪里程计运动预测"]
  I["初始位姿与协方差或全局初始化"] --> A["带权位姿粒子"]
  A --> P
  P --> L
  L --> W["权重归一化及快慢均值"]
  W --> R["KLD 重采样及可选均匀补样"]
  R --> A
  R --> H["聚类和总体协方差"]
  H --> Q["amcl_pose 与 map→odom TF"]
  O --> Q
```

### 2. 运动模型与观测模型不是一回事

差速模型把 odom 位姿差分解为旋转1、平移、旋转2，并按 alpha1–4 的旋转与平移平方项产生高斯扰动；全向模型额外有横移噪声 alpha5。对半径很小的原地旋转，差速模型避免用不可靠平移方向计算第一段旋转。用户可选择 Humble 的 `nav2_amcl::DifferentialMotionModel` 或 `nav2_amcl::OmniMotionModel` 插件，也可以实现独立运动插件。实际使用应依据底盘/腿里程计的运动与误差，不由机器人名字决定。

| 激光模型 | 对每个粒子计算 | 聚合（Humble 1.1.18 源码） |
|---|---|---|
| beam | Bresenham 射线测距预测与实际距离差；hit/short/max/random 四分量 | $p=1+\sum p_z^3$ |
| likelihood_field（默认） | 用假设位姿计算激光端点，再查距最近已占据格的截断距离 $d$；$p_z=z_{hit}e^{-d^2/(2\sigma^2)}+z_{rand}/r_{max}$ | $p=1+\sum p_z^3$；忽略 max-range 与 NaN |
| likelihood_field_prob | 同类距离场，支持基于粒子共识 beam skip | $p=\exp(\sum\log p_z)$；初始未收敛不跳束，严重不匹配回退全部束 |

默认 field 是地图端点距离场打分，不是激光 ICP/NDT 迭代配准。普通 field 和 beam 的源码明确采用经验立方加和，不能误称严格独立贝叶斯乘积。全图距离场在激光对象构造时建立，距离截断参数 `laser_likelihood_max_dist` 不是 Nav2 costmap 的避障 inflation_radius。

### 3. KLD 控制粒子预算、快慢权重负责恢复

参考 [Fox 2001](paper-kld-sampling-2001.md)。Humble `pf_kdtree.c` 使用 0.5m×0.5m×10° 网格计新粒子集的占据 bin（叶子数 k）；`pf_resample_limit` 在 k>1 时返回

$\operatorname{clip}\left(\left\lceil \frac{k-1}{2\epsilon}\left(1-\frac{2}{9(k-1)}+z\sqrt{\frac{2}{9(k-1)}}\right)^3\right\rceil,N_{min},N_{max}\right)$

k≤1 直接返回 Nmax；while 重采样在实际样本数严格大于阈值才停，同时不超过 max。源码默认 `pf_err=0.05`、`pf_z=0.99`，后者直接代入正态分位数 $z$，而文档举例 99% percentile 为 2.33；**不要把默认 0.99 当作已经具有 99% 的统计保证**。例如 k=100，默认公式阈值 1129，使用 z=2.326347874 则 1347（独立按公式算数值，非实际 ROS2 运行）。样本上限会截断理论要求。

恢复的快慢权重是另一逻辑：每次观测更新时对归一化前粒子平均权重维护快、慢 EMA，当快均值下降比慢均值更快，以 $\max(0,1-w_{fast}/w_{slow})$ 概率从全图自由空间随机产生位姿。源码默认两 alpha 都为0，因此不能认为默认启用了可靠自动脱困。文档中的0.1/0.001是建议试验值，需在真实地图回放中测试。与 [Robust Mixture-MCL](paper-robust-mcl-2001.md) 的 scan 条件提议不同。全局重新初始化服务则显式清空并均匀铺粒子。

### 4. TF 与估计发布

设 $T^a_b$ 表示从 b 到 a 的变换，则 $T^{map}_{odom}=T^{map}_{base}(T^{odom}_{base})^{-1}$。全局定位修正这条边，odom→base 通常由底盘估计器（可为 wheel/leg odom + IMU EKF）负责，base→laser 由 URDF/外参提供。AMCL 选最大权重簇的位姿均值，但输出总体粒子协方差，而不是该簇的协方差。TF stamp 设 scan stamp+transform_tolerance，旧 TF 也可能被重发；不能把未来时间戳或发布频率当真实新测量、低时延或定位正确的证据。

## 源码运行时序图

```mermaid
sequenceDiagram
  participant L as lifecycle manager
  participant A as AmclNode
  participant M as MapServer
  participant F as TF MessageFilter
  participant O as MotionModel
  participant S as LaserModel
  participant P as ParticleFilter
  participant T as TF and pose publishers
  L->>A: configure and activate
  M->>A: mapReceived
  A->>A: convertMap and createFreeSpaceVector
  F->>A: laserReceived at scan stamp
  A->>A: getOdomPose and shouldUpdateFilter
  opt filter update
    A->>O: odometryUpdate
    O->>P: update particle poses
    A->>S: updateFilter sensorUpdate
    S->>P: pf_update_sensor
    opt resample interval reached
      A->>P: pf_update_resample
      P->>P: KLD limit and cluster stats
    end
    A->>T: publishParticleCloud
  end
  opt publication allowed
    A->>P: getMaxWeightHyp
    A->>T: publishAmclPose
    A->>T: calculate and send map to odom
  end
```

核对 `localization_launch.py`、`amcl_node.cpp`（618–731、768–852、876–1017、1499–1613）、`pf.c`、motion_model / sensors 源文件；初次激光不进行非零 odom 预测，若无 active、map 或 TF 则不能处理，若初始位姿未知不发布 pose/TF。非重采样周期可仅重发旧 TF，此处时序图为主要路径而非每帧都运行。

## 工程实践

### Humble 1.1.18 参数速查（构造器与官方 YAML）

| 参数 | 固定版本默认值 | 判断与用途 |
|---|---|---|
| min_particles/max_particles | 500/2000 | 每次重采样搜索预算，不越多越准 |
| pf_err/pf_z | 0.05/0.99 | 参见上文 z 含义；无绝对误差保证 |
| alpha1–5 | 均0.2 | 运动噪声（1旋转→旋转，2平移→旋转，3平移→平移，4旋转→平移，5全向额外横向） |
| update_min_d/a | 0.25 m/0.2 rad | abs(dx) 或 abs(dy) 超过阈值，或转角；不是固定 Hz |
| resample_interval | 1 | 每次有效更新默认重采样 |
| max_beams | 60 | 采样束数目标；普通模型整数 step 可使实际稍多 |
| laser_model_type | likelihood_field | 如需 beam skip 比较 prob 模型 |
| sigma_hit / laser_likelihood_max_dist | 0.2 m / 2.0 m | 地图端点距离匹配的尺度与截断 |
| z_hit/z_rand/z_short/z_max | .5/.5/.05/.05 | field 仅读取前两项；切换 beam 需核四项和并重新验收 |
| lambda_short | 0.1 | beam 专属短距离分量 |
| laser_min_range/max_range | -1.0/100.0 m | -1使用消息值，max取消息与设定的较小值；低于最小距离按最大测距处理 |
| do_beamskip | false | 只在 prob 模型实现，有收敛条件 |
| beam_skip_distance / threshold / error_threshold | .5 m/.3/.9 | 共识不够则跳束，跳太多全量回退 |
| recovery_alpha_fast/slow | 0/0 | 恢复补样默认无快慢适应 |
| transform_tolerance/tf_broadcast | 1.0 s/true | TF 未来有效窗口及唯一广播方 |
| global/base/odom frames | map/base_footprint/odom | 与本体 TF 对齐 |
| scan_topic/map_topic | scan/map | 可命名空间重映射 |
| set_initial_pose / always_reset_initial_pose / first_map_only | false/false/false | 初始化、重置先验与是否只接首张地图 |

Rolling 官方配置文档虽有 `random_seed`、`introspection_mode`，1.1.18 构造器未声明这些参数；不要复制新版本 YAML 当作 Humble 原生配置。save_pose_rate 参数换算 period，但固定源码未见定时保存调用，cleanup 在 set_initial_pose 时写回参数，不等价于持久化到磁盘。固定版本配置仅为参考，部署前以 `ros2 pkg xml nav2_amcl` / 参数描述与用户实际版本为准。

### 建图完成后的定位检查

在受控仿真/离线后开始，启动地图与定位节点的官方 launch 即可独立于规划器检查（把路径改成自己的地图、参数与时钟）：

```bash
ros2 launch nav2_bringup localization_launch.py map:=/path/to/map.yaml params_file:=/path/to/nav2_params.yaml use_sim_time:=false
ros2 lifecycle get /amcl
ros2 topic info /scan -v
ros2 topic info /map -v
ros2 run tf2_ros tf2_echo odom base_footprint
ros2 run tf2_ros tf2_echo map odom
ros2 topic echo /amcl_pose --once
ros2 topic echo /particle_cloud --once
```

RViz 的 2D Pose Estimate 发布 `initialpose`，要求 map 坐标系与合理协方差。受控测试使用 `reinitialize_global_localization`（std_srvs/srv/Empty，均匀全图），`request_nomotion_update`（std_srvs/srv/Empty，设置下一次 scan 强制更新）；另提供 `set_initial_pose`（nav2_msgs/srv/SetInitialPose）。不要把这些服务当作导航运动许可。在确认地图及 scan 都新鲜、pose 与 TF 的候选唯一且地标/独立定位交叉验证之前，先暂停导航。真机应用中不能在行进时任意触发全局初始化。

### 建议调参顺序

1. 地图准确性、分辨率/原点、scan timestamp、TF 外参与唯一发布者、消息 QoS、时钟先验通过；再调运动模型及 alpha，对比直走、原地转向、侧移的真实 odom 误差。
2. 再使用固定 scan、先验与地图，按场景调 sigma_hit、max_beams 及观测模型；狭窄匹配力强但地图变化、标定误差更容易降低权重。beam skip 不等于默认动态障碍过滤。
3. 最后调粒子规模、KLD 与恢复。固定同一数据检查失位恢复的成功分母、错误接受率、超时、CPU P95 处理时间及观测年龄；不要只看方差或 rviz 粒子收拢。

## 局限与风险

2D 静态障碍地图假设在玻璃、反射、重复几何、过时地图、人群与地面坡度下易失效。粒子收敛只能说明估计集中，不能保证真值正确。Humble convergence 源码甚至仅检查粒子 x/y 偏离均值是否超过默认 0.5m（不直接判 yaw），与安全恢复门槛不同。多模态或坏地图必须单独设计检测、重定位和导航停止条件。本次未在用户机器人上执行，也不提供实际机器人误差或延迟数字。

## 关联页面

- [MCL（AAAI 1999）](paper-mcl-1999.md)
- [KLD-Sampling（NIPS 2001）](paper-kld-sampling-2001.md)
- [Robust Mixture-MCL（AI 2001）](paper-robust-mcl-2001.md)
- [Navigation2](navigation2.md)
- [里程计和激光融合定位](../methods/lidar-odometry-fusion.md)
- [机器人状态估计流程](../methods/robot-state-estimation-workflow.md)
- [导航纵深 Stage 1](../../roadmap/depth-navigation.md)

## 参考来源

- [Nav2 Humble 固定代码精读](../../sources/repos/nav2-amcl-humble.md)
- [Nav2 配置文档与版本核对](../../sources/sites/nav2-amcl-configuration.md)
- [MCL 原始论文](../../sources/papers/mcl-fox-aaai-1999.md)
- [KLD 原始论文](../../sources/papers/kld-sampling-fox-nips-2001.md)
- [Robust MCL 原始论文](../../sources/papers/robust-mcl-thrun-ai-2001.md)

## 推荐继续阅读

- [Humble 1.1.18 源码](https://github.com/ros-navigation/navigation2/tree/1c68c212db01f9f75fcb8263a0fbb5dfa711bdea/nav2_amcl)
- [Rolling 官方 AMCL 配置](https://docs.nav2.org/rolling/configuration_and_development/configuration_guide/others/configuring_amcl/)
- [Humble AMCL API README](https://api.nav2.org/nav2-humble/html/md_nav2_amcl_README.html)
