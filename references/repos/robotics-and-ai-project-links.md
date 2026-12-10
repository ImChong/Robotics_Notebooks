---
type: reference_page
status: complete
topic: [vla, navigation]
summary: "242 个 GitHub 项目的直达链接，按 22 个主题导航，复用可匹配的站内条目，不将索引仓或本站建成项目节点。"
sources:
  - https://github.com/allenai/molmoact2
  - https://github.com/UZ-SLAMLab/ORB_SLAM3
  - https://github.com/NVlabs/cosmos-policy
updated: 2026-12-10
---

# 机器人与 AI 项目链接索引 | Robotics and AI Project Links

**首屏导读**：242 个外部仓库、22 个主题。每行链接到一个唯一的站内仓库详情；已存在且指向同一仓的主要详情直接复用。若一个仓库关联多篇独立论文，论文可继续保留自身节点。

## 按问题找项目

| 想找什么 | 先读 |
| --- | --- |
| 模型、动作表示及运行方式 | [VLA 纵深](../../roadmap/depth-vla.md) · [世界动作模型纵深](../../roadmap/depth-wam.md) |
| 建图、定位和多传感器 | [导航纵深](../../roadmap/depth-navigation.md) · [传感器融合](../../wiki/concepts/sensor-fusion.md) |
| 机器人、仿真和训练实现 | [人形及腿足项目](humanoid-projects.md) · [仿真平台](simulation.md) · [RL 框架](rl-frameworks.md) |

## 收录和去重规则

```mermaid
flowchart LR
  I["分类清单"] --> K["核对 GitHub 仓库身份"]
  K -->|已有同仓详情| R["复用独立详情"]
  K -->|没有独立详情| N["建立一手来源可追踪的详情"]
  R --> V["校验链接一对一"]
  N --> V
```

## 分类项目

详情记录项目身份、上游资料和验证边界，不是逐仓编译、许可或可复现性审查。源码、权重及数据使用条件以各自发布方为准。

### 1. 🤖 VLA & 具身智能基础模型 (Vision-Language-Action / Foundation Models)（19 项）

- [allenai/molmoact2](https://github.com/allenai/molmoact2)｜[独立详情](../../wiki/entities/paper-molmoact2.md)
- [allenzren/open-pi-zero](https://github.com/allenzren/open-pi-zero)｜[独立详情](../../wiki/entities/repo-allenzren-open-pi-zero.md)
- [dexmal/dexbotic](https://github.com/dexmal/dexbotic)｜[独立详情](../../wiki/entities/dexmal-dm05.md)
- [FluxVLA/FluxVLA](https://github.com/FluxVLA/FluxVLA)｜[独立详情](../../wiki/entities/fluxvla-engine.md)
- [gen-robot/RL4VLA](https://github.com/gen-robot/RL4VLA)｜[独立详情](../../wiki/entities/repo-gen-robot-rl4vla.md)
- [huangwl18/VoxPoser](https://github.com/huangwl18/VoxPoser)｜[独立详情](../../wiki/entities/paper-voxposer.md)
- [NVIDIA/Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T)｜[独立详情](../../wiki/entities/isaac-gr00t.md)
- [NVlabs/cosmos-policy](https://github.com/NVlabs/cosmos-policy)｜[独立详情](../../wiki/entities/repo-nvlabs-cosmos-policy.md)
- [OpenDriveLab/UniVLA](https://github.com/OpenDriveLab/UniVLA)｜[独立详情](../../wiki/entities/paper-rcl-2505-06111-univla-learning-to-act-anywhere-with-task-centri.md)
- [openvla/openvla](https://github.com/openvla/openvla)｜[独立详情](../../wiki/entities/paper-openvla.md)
- [Physical-Intelligence/openpi](https://github.com/Physical-Intelligence/openpi)｜[独立详情](../../wiki/entities/paper-pi0.md)
- [PRIME-RL/SimpleVLA-RL](https://github.com/PRIME-RL/SimpleVLA-RL)｜[独立详情](../../wiki/entities/paper-simplevla-rl.md)
- [priyasundaresan/homer](https://github.com/priyasundaresan/homer)｜[独立详情](../../wiki/entities/repo-priyasundaresan-homer.md)
- [QwenLM/Qwen-RobotNav](https://github.com/QwenLM/Qwen-RobotNav)｜[独立详情](../../wiki/entities/qwen-robot-nav.md)
- [RLinf/LaWAM](https://github.com/RLinf/LaWAM)｜[独立详情](../../wiki/entities/paper-lawam.md)
- [Robbyant/lingbot-va](https://github.com/Robbyant/lingbot-va)｜[独立详情](../../wiki/entities/paper-sa-2601-21998-lingbot-va-causal-video-action-world-model-for-g.md)
- [WM-PO/WMPO](https://github.com/WM-PO/WMPO)｜[独立详情](../../wiki/entities/paper-sa-2511-09515-wmpo-world-model-based-policy-optimization-for-v.md)
- [wsakobe/TrackVLA](https://github.com/wsakobe/TrackVLA)｜[独立详情](../../wiki/entities/repo-wsakobe-trackvla.md)
- [zst1406217/VR-Robo](https://github.com/zst1406217/VR-Robo)｜[独立详情](../../wiki/entities/repo-zst1406217-vr-robo.md)

### 2. 🦾 模仿学习 & 机械臂操作 / Teleoperation（14 项）

- [aCodeDog/legged-robots-manipulation](https://github.com/aCodeDog/legged-robots-manipulation)｜[独立详情](../../wiki/entities/legged-robots-manipulation.md)
- [anubhav1772/6-dof-robotic-arm](https://github.com/anubhav1772/6-dof-robotic-arm)｜[独立详情](../../wiki/entities/repo-anubhav1772-6-dof-robotic-arm.md)
- [huggingface/lerobot](https://github.com/huggingface/lerobot)｜[独立详情](../../wiki/entities/lerobot.md)
- [husky/husky_manipulation](https://github.com/husky/husky_manipulation)｜[独立详情](../../wiki/entities/repo-husky-husky-manipulation.md)
- [lFatality/ros_moveit_gazebo_ws](https://github.com/lFatality/ros_moveit_gazebo_ws)｜[独立详情](../../wiki/entities/repo-lfatality-ros-moveit-gazebo-ws.md)
- [MarkFzp/act-plus-plus](https://github.com/MarkFzp/act-plus-plus)｜[独立详情](../../wiki/entities/repo-markfzp-act-plus-plus.md)
- [MarkFzp/mobile-aloha](https://github.com/MarkFzp/mobile-aloha)｜[独立详情](../../wiki/entities/repo-markfzp-mobile-aloha.md)
- [Robotics-STAR-Lab/REMANI-Planner](https://github.com/Robotics-STAR-Lab/REMANI-Planner)｜[独立详情](../../wiki/entities/repo-robotics-star-lab-remani-planner.md)
- [RoboTwin-Platform/RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin)｜[独立详情](../../wiki/entities/robotwin.md)
- [Tian-Nian/control_your_robot](https://github.com/Tian-Nian/control_your_robot)｜[独立详情](../../wiki/entities/repo-tian-nian-control-your-robot.md)
- [tonyzhaozh/act](https://github.com/tonyzhaozh/act)｜[独立详情](../../wiki/entities/paper-act.md)
- [tonyzhaozh/aloha](https://github.com/tonyzhaozh/aloha)｜[独立详情](../../wiki/entities/aloha.md)
- [tud-amr/m3p2i-aip](https://github.com/tud-amr/m3p2i-aip)｜[独立详情](../../wiki/entities/repo-tud-amr-m3p2i-aip.md)
- [zhanghengsjtu/mobile_manipulator_ros_simulation](https://github.com/zhanghengsjtu/mobile_manipulator_ros_simulation)｜[独立详情](../../wiki/entities/repo-zhanghengsjtu-mobile-manipulator-ros-simulation.md)

### 3. 🦾 SO-ARM / SO-101 等低成本机械臂平台（4 项）

- [commanderfun/STS3215](https://github.com/commanderfun/STS3215)｜[独立详情](../../wiki/entities/repo-commanderfun-sts3215.md)
- [legalaspro/so101-ros-physical-ai](https://github.com/legalaspro/so101-ros-physical-ai)｜[独立详情](../../wiki/entities/repo-legalaspro-so101-ros-physical-ai.md)
- [MuammerBay/isaac_so_arm101](https://github.com/MuammerBay/isaac_so_arm101)｜[独立详情](../../wiki/entities/repo-muammerbay-isaac-so-arm101.md)
- [TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100)｜[独立详情](../../wiki/entities/painode-170-soarm100.md)

### 4. 🧍 人形机器人 (Humanoid)（11 项）

- [DAVIAN-Robotics/PHUMA](https://github.com/DAVIAN-Robotics/PHUMA)｜[独立详情](../../wiki/entities/dataset-bfm-phuma.md)
- [HUST-3W/GMR_autoik](https://github.com/HUST-3W/GMR_autoik)｜[独立详情](../../wiki/entities/repo-hust-3w-gmr-autoik.md)
- [InternRobotics/HoST](https://github.com/InternRobotics/HoST)｜[独立详情](../../wiki/entities/paper-host-humanoid-standingup.md)
- [LeCAR-Lab/BFM-Zero](https://github.com/LeCAR-Lab/BFM-Zero)｜[独立详情](../../wiki/entities/paper-bfm-zero.md)
- [limxdynamics/tron1-rl-isaaclab](https://github.com/limxdynamics/tron1-rl-isaaclab)｜[独立详情](../../wiki/entities/repo-limxdynamics-tron1-rl-isaaclab.md)
- [NVlabs/GR00T-WholeBodyControl](https://github.com/NVlabs/GR00T-WholeBodyControl)｜[独立详情](../../wiki/entities/nvidia-sonic.md)
- [Open-X-Humanoid/TienKung-Lab](https://github.com/Open-X-Humanoid/TienKung-Lab)｜[独立详情](../../wiki/entities/tienkung-lab.md)
- [Renforce-Dynamics/beyondAMP](https://github.com/Renforce-Dynamics/beyondAMP)｜[独立详情](../../wiki/entities/repo-renforce-dynamics-beyondamp.md)
- [Roboparty/roboto_origin](https://github.com/Roboparty/roboto_origin)｜[独立详情](../../wiki/entities/roboto-origin.md)
- [YanjieZe/GMR](https://github.com/YanjieZe/GMR)｜[独立详情](../../wiki/entities/repo-yanjieze-gmr.md)
- [zju3dv/GVHMR](https://github.com/zju3dv/GVHMR)｜[独立详情](../../wiki/entities/gvhmr.md)

### 5. 🐕 四足机器人 (Quadruped)（11 项）

- [ARCaD-Lab-UM/RF-MPC](https://github.com/ARCaD-Lab-UM/RF-MPC)｜[独立详情](../../wiki/entities/repo-arcad-lab-um-rf-mpc.md)
- [chvmp/champ](https://github.com/chvmp/champ)｜[独立详情](../../wiki/entities/champ-quadruped-controller.md)
- [felipemohr/IsaacLab-Quadruped-Tasks](https://github.com/felipemohr/IsaacLab-Quadruped-Tasks)｜[独立详情](../../wiki/entities/repo-felipemohr-isaaclab-quadruped-tasks.md)
- [Mehooz/vision4leg](https://github.com/Mehooz/vision4leg)｜[独立详情](../../wiki/entities/repo-mehooz-vision4leg.md)
- [mike4192/spotMicro](https://github.com/mike4192/spotMicro)｜[独立详情](../../wiki/entities/spotmicro-ros-mike4192.md)
- [mit-biomimetics/Cheetah-Software](https://github.com/mit-biomimetics/Cheetah-Software)｜[独立详情](../../wiki/entities/mit-mini-cheetah.md)
- [OpenQuadruped/spot_mini_mini](https://github.com/OpenQuadruped/spot_mini_mini)｜[独立详情](../../wiki/entities/spot-mini-mini.md)
- [PetoiCamp/OpenCat-Quadruped-Robot](https://github.com/PetoiCamp/OpenCat-Quadruped-Robot)｜[独立详情](../../wiki/entities/petoi-bittle-opencat.md)
- [PMY9527/QUAD-MPC-SIM-HW](https://github.com/PMY9527/QUAD-MPC-SIM-HW)｜[独立详情](../../wiki/entities/repo-pmy9527-quad-mpc-sim-hw.md)
- [shaheenbharwani/sim2real-3d-printed-quadruped](https://github.com/shaheenbharwani/sim2real-3d-printed-quadruped)｜[独立详情](../../wiki/entities/repo-shaheenbharwani-sim2real-3d-printed-quadruped.md)
- [silvery107/rl-mpc-locomotion](https://github.com/silvery107/rl-mpc-locomotion)｜[独立详情](../../wiki/entities/rl-mpc-locomotion.md)

### 6. 🚶 Locomotion / 腿式运动学习（3 项）

- [chengxuxin/extreme-parkour](https://github.com/chengxuxin/extreme-parkour)｜[独立详情](../../wiki/entities/extreme-parkour.md)
- [lucidrains/locoformer](https://github.com/lucidrains/locoformer)｜[独立详情](../../wiki/entities/repo-lucidrains-locoformer.md)
- [yang-zj1026/legged-loco](https://github.com/yang-zj1026/legged-loco)｜[独立详情](../../wiki/entities/repo-yang-zj1026-legged-loco.md)

### 7. 🎯 强化学习 (RL 算法 / Sim-to-Real / 课程)（8 项）

- [abmoRobotics/RLRoverLab](https://github.com/abmoRobotics/RLRoverLab)｜[独立详情](../../wiki/entities/repo-abmorobotics-rlroverlab.md)
- [danijar/dreamerv3](https://github.com/danijar/dreamerv3)｜[独立详情](../../wiki/entities/paper-shenlan-wm-13-dreamerv3.md)
- [eureka-research/DrEureka](https://github.com/eureka-research/DrEureka)｜[独立详情](../../wiki/entities/paper-dreureka-sim-to-real.md)
- [HybridRobotics/whole_body_tracking](https://github.com/HybridRobotics/whole_body_tracking)｜[独立详情](../../wiki/entities/repo-hybridrobotics-whole-body-tracking.md)
- [leggedrobotics/rsl_rl](https://github.com/leggedrobotics/rsl_rl)｜[独立详情](../../wiki/entities/rsl-rl.md)
- [NVlabs/COMPASS](https://github.com/NVlabs/COMPASS)｜[独立详情](../../wiki/entities/compass.md)
- [project-instinct/InstinctLab](https://github.com/project-instinct/InstinctLab)｜[独立详情](../../wiki/entities/repo-project-instinct-instinctlab.md)
- [Tsinghua-MARS-Lab/StateTransformer](https://github.com/Tsinghua-MARS-Lab/StateTransformer)｜[独立详情](../../wiki/entities/repo-tsinghua-mars-lab-statetransformer.md)

### 8. 🧭 移动机器人导航（9 项）

- [2473o/PCT_planner](https://github.com/2473o/PCT_planner)｜[独立详情](../../wiki/entities/repo-2473o-pct-planner.md)
- [81578823/3D_navigation_PCTplanner](https://github.com/81578823/3D_navigation_PCTplanner)｜[独立详情](../../wiki/entities/repo-81578823-3d-navigation-pctplanner.md)
- [amap-cvlab/ABot-Navigation](https://github.com/amap-cvlab/ABot-Navigation)｜[独立详情](../../wiki/entities/paper-abot-n1.md)
- [byangw/PCT_planner](https://github.com/byangw/PCT_planner)｜[独立详情](../../wiki/entities/repo-byangw-pct-planner.md)
- [InternRobotics/InternNav](https://github.com/InternRobotics/InternNav)｜[独立详情](../../wiki/entities/paper-rcl-2512-08186-ground-slow-move-fast-a-dual-system-foundation-m.md)
- [upasana099/Autonomous-Navigation-of-Mobile-Manipulator](https://github.com/upasana099/Autonomous-Navigation-of-Mobile-Manipulator)｜[独立详情](../../wiki/entities/repo-upasana099-autonomous-navigation-of-mobile-manipulator.md)
- [Zhefan-Xu/NavRL](https://github.com/Zhefan-Xu/NavRL)｜[独立详情](../../wiki/entities/repo-zhefan-xu-navrl.md)
- [ZJU-FAST-Lab/Terrestrial-Aerial-Navigation](https://github.com/ZJU-FAST-Lab/Terrestrial-Aerial-Navigation)｜[独立详情](../../wiki/entities/repo-zju-fast-lab-terrestrial-aerial-navigation.md)
- [zm0612/Hybrid_A_Star](https://github.com/zm0612/Hybrid_A_Star)｜[独立详情](../../wiki/entities/repo-zm0612-hybrid-a-star.md)

### 9. 🛩️ 无人机 / UAV / Aerial Robotics（12 项）

- [ARK-Electronics/ROS2_PX4_Offboard_Example](https://github.com/ARK-Electronics/ROS2_PX4_Offboard_Example)｜[独立详情](../../wiki/entities/repo-ark-electronics-ros2-px4-offboard-example.md)
- [ethz-asl/mav_voxblox_planning](https://github.com/ethz-asl/mav_voxblox_planning)｜[独立详情](../../wiki/entities/repo-ethz-asl-mav-voxblox-planning.md)
- [HenryHuYu/DiffPhysDrone](https://github.com/HenryHuYu/DiffPhysDrone)｜[独立详情](../../wiki/entities/repo-henryhuyu-diffphysdrone.md)
- [HKUST-Aerial-Robotics/EPSILON](https://github.com/HKUST-Aerial-Robotics/EPSILON)｜[独立详情](../../wiki/entities/repo-hkust-aerial-robotics-epsilon.md)
- [HKUST-Aerial-Robotics/FIESTA](https://github.com/HKUST-Aerial-Robotics/FIESTA)｜[独立详情](../../wiki/entities/repo-hkust-aerial-robotics-fiesta.md)
- [HKUST-Aerial-Robotics/Teach-Repeat-Replan](https://github.com/HKUST-Aerial-Robotics/Teach-Repeat-Replan)｜[独立详情](../../wiki/entities/repo-hkust-aerial-robotics-teach-repeat-replan.md)
- [monemati/PX4-ROS2-Gazebo-YOLOv8](https://github.com/monemati/PX4-ROS2-Gazebo-YOLOv8)｜[独立详情](../../wiki/entities/repo-monemati-px4-ros2-gazebo-yolov8.md)
- [rongbohou/px4_fast_planner](https://github.com/rongbohou/px4_fast_planner)｜[独立详情](../../wiki/entities/repo-rongbohou-px4-fast-planner.md)
- [SJTU-ViSYS-team/Avoid-MPC](https://github.com/SJTU-ViSYS-team/Avoid-MPC)｜[独立详情](../../wiki/entities/repo-sjtu-visys-team-avoid-mpc.md)
- [ZJU-FAST-Lab/ego-planner](https://github.com/ZJU-FAST-Lab/ego-planner)｜[独立详情](../../wiki/entities/repo-zju-fast-lab-ego-planner.md)
- [ZJU-FAST-Lab/ego-planner-swarm](https://github.com/ZJU-FAST-Lab/ego-planner-swarm)｜[独立详情](../../wiki/entities/ego-planner-swarm.md)
- [ZJU-FAST-Lab/EVA-planner](https://github.com/ZJU-FAST-Lab/EVA-planner)｜[独立详情](../../wiki/entities/repo-zju-fast-lab-eva-planner.md)

### 10. 🗺️ SLAM (Visual / LiDAR / RGBD)（19 项）

- [Cc19245/LVI-SAM-Easyused](https://github.com/Cc19245/LVI-SAM-Easyused)｜[独立详情](../../wiki/entities/repo-cc19245-lvi-sam-easyused.md)
- [cpymaple/ORB-SLAM3-YOLOv3](https://github.com/cpymaple/ORB-SLAM3-YOLOv3)｜[独立详情](../../wiki/entities/repo-cpymaple-orb-slam3-yolov3.md)
- [dachengxiaocheng/NDT-Transformer](https://github.com/dachengxiaocheng/NDT-Transformer)｜[独立详情](../../wiki/entities/repo-dachengxiaocheng-ndt-transformer.md)
- [EndlessLoops/ORB_SLAM3_ROS2](https://github.com/EndlessLoops/ORB_SLAM3_ROS2)｜[独立详情](../../wiki/entities/repo-endlessloops-orb-slam3-ros2.md)
- [Ewenwan/ORB_SLAM2_SSD_Semantic](https://github.com/Ewenwan/ORB_SLAM2_SSD_Semantic)｜[独立详情](../../wiki/entities/repo-ewenwan-orb-slam2-ssd-semantic.md)
- [Factor-Robotics/Roller-Coaster-SLAM-Dataset](https://github.com/Factor-Robotics/Roller-Coaster-SLAM-Dataset)｜[独立详情](../../wiki/entities/repo-factor-robotics-roller-coaster-slam-dataset.md)
- [HKUST-Aerial-Robotics/VINS-Fusion](https://github.com/HKUST-Aerial-Robotics/VINS-Fusion)｜[独立详情](../../wiki/entities/vins-fusion.md)
- [introlab/rtabmap](https://github.com/introlab/rtabmap)｜[独立详情](../../wiki/entities/rtabmap.md)
- [JingwenWang95/DSP-SLAM](https://github.com/JingwenWang95/DSP-SLAM)｜[独立详情](../../wiki/entities/repo-jingwenwang95-dsp-slam.md)
- [JokerJohn/LIO_SAM_6AXIS](https://github.com/JokerJohn/LIO_SAM_6AXIS)｜[独立详情](../../wiki/entities/repo-jokerjohn-lio-sam-6axis.md)
- [LeonardoDiCaprio1/Map_ORBSLAM_ROS](https://github.com/LeonardoDiCaprio1/Map_ORBSLAM_ROS)｜[独立详情](../../wiki/entities/repo-leonardodicaprio1-map-orbslam-ros.md)
- [lturing/ORB_SLAM3_FAST_IMU_INIT](https://github.com/lturing/ORB_SLAM3_FAST_IMU_INIT)｜[独立详情](../../wiki/entities/repo-lturing-orb-slam3-fast-imu-init.md)
- [ov2slam/ov2slam](https://github.com/ov2slam/ov2slam)｜[独立详情](../../wiki/entities/repo-ov2slam-ov2slam.md)
- [SlamMate/CDS-SLAM-Semantic-mapping-in-dynamic-environment](https://github.com/SlamMate/CDS-SLAM-Semantic-mapping-in-dynamic-environment)｜[独立详情](../../wiki/entities/repo-slammate-cds-slam-semantic-mapping-in-dynamic-environment.md)
- [TixiaoShan/LVI-SAM](https://github.com/TixiaoShan/LVI-SAM)｜[独立详情](../../wiki/entities/paper-lvi-sam.md)
- [UZ-SLAMLab/ORB_SLAM3](https://github.com/UZ-SLAMLab/ORB_SLAM3)｜[独立详情](../../wiki/entities/orb-slam3.md)
- [zang09/ORB-SLAM3-STEREO-FIXED](https://github.com/zang09/ORB-SLAM3-STEREO-FIXED)｜[独立详情](../../wiki/entities/repo-zang09-orb-slam3-stereo-fixed.md)
- [zang09/ORB_SLAM3_ROS2](https://github.com/zang09/ORB_SLAM3_ROS2)｜[独立详情](../../wiki/entities/repo-zang09-orb-slam3-ros2.md)
- [zinuok/VINS-Fusion-ROS2](https://github.com/zinuok/VINS-Fusion-ROS2)｜[独立详情](../../wiki/entities/repo-zinuok-vins-fusion-ros2.md)

### 11. 📡 VIO / GNSS / 多传感器融合 / 标定（19 项）

- [aau-cns/insane_dataset_tools](https://github.com/aau-cns/insane_dataset_tools)｜[独立详情](../../wiki/entities/repo-aau-cns-insane-dataset-tools.md)
- [boxuLibrary/drt-vio-init](https://github.com/boxuLibrary/drt-vio-init)｜[独立详情](../../wiki/entities/repo-boxulibrary-drt-vio-init.md)
- [CruxDevStuff/allan_ros2](https://github.com/CruxDevStuff/allan_ros2)｜[独立详情](../../wiki/entities/repo-cruxdevstuff-allan-ros2.md)
- [dzunigan/imu_initialization](https://github.com/dzunigan/imu_initialization)｜[独立详情](../../wiki/entities/repo-dzunigan-imu-initialization.md)
- [ethz-asl/kalibr](https://github.com/ethz-asl/kalibr)｜[独立详情](../../wiki/entities/kalibr.md)
- [HKUST-Aerial-Robotics/gnss_comm](https://github.com/HKUST-Aerial-Robotics/gnss_comm)｜[独立详情](../../wiki/entities/repo-hkust-aerial-robotics-gnss-comm.md)
- [HKUST-Aerial-Robotics/GVINS](https://github.com/HKUST-Aerial-Robotics/GVINS)｜[独立详情](../../wiki/entities/repo-hkust-aerial-robotics-gvins.md)
- [HKUST-Aerial-Robotics/GVINS-Dataset](https://github.com/HKUST-Aerial-Robotics/GVINS-Dataset)｜[独立详情](../../wiki/entities/repo-hkust-aerial-robotics-gvins-dataset.md)
- [i2Nav-WHU/IC-GVINS](https://github.com/i2Nav-WHU/IC-GVINS)｜[独立详情](../../wiki/entities/repo-i2nav-whu-ic-gvins.md)
- [i2Nav-WHU/OB_GINS](https://github.com/i2Nav-WHU/OB_GINS)｜[独立详情](../../wiki/entities/repo-i2nav-whu-ob-gins.md)
- [JiangboSong251/R2-GVIO](https://github.com/JiangboSong251/R2-GVIO)｜[独立详情](../../wiki/entities/repo-jiangbosong251-r2-gvio.md)
- [SJTU-ViSYS/M2DGR](https://github.com/SJTU-ViSYS/M2DGR)｜[独立详情](../../wiki/entities/repo-sjtu-visys-m2dgr.md)
- [symao/vio_evaluation](https://github.com/symao/vio_evaluation)｜[独立详情](../../wiki/entities/repo-symao-vio-evaluation.md)
- [tomojitakasu/RTKLIB](https://github.com/tomojitakasu/RTKLIB)｜[独立详情](../../wiki/entities/repo-tomojitakasu-rtklib.md)
- [UCR-Robotics/Citrus-Farm-Dataset](https://github.com/UCR-Robotics/Citrus-Farm-Dataset)｜[独立详情](../../wiki/entities/repo-ucr-robotics-citrus-farm-dataset.md)
- [weisongwen/UrbanLoco](https://github.com/weisongwen/UrbanLoco)｜[独立详情](../../wiki/entities/repo-weisongwen-urbanloco.md)
- [ydsf16/imu_gps_localization](https://github.com/ydsf16/imu_gps_localization)｜[独立详情](../../wiki/entities/repo-ydsf16-imu-gps-localization.md)
- [zju3dv/vig-init](https://github.com/zju3dv/vig-init)｜[独立详情](../../wiki/entities/repo-zju3dv-vig-init.md)
- [zm0612/eskf-gps-imu-fusion](https://github.com/zm0612/eskf-gps-imu-fusion)｜[独立详情](../../wiki/entities/repo-zm0612-eskf-gps-imu-fusion.md)

### 12. 📦 建图 / 3D 重建 / 体素 / 场图（8 项）

- [ANYbotics/grid_map](https://github.com/ANYbotics/grid_map)｜[独立详情](../../wiki/entities/repo-anybotics-grid-map.md)
- [ethz-asl/voxblox](https://github.com/ethz-asl/voxblox)｜[独立详情](../../wiki/entities/repo-ethz-asl-voxblox.md)
- [hovsg/HOV-SG](https://github.com/hovsg/HOV-SG)｜[独立详情](../../wiki/entities/repo-hovsg-hov-sg.md)
- [niessner/VoxelHashing](https://github.com/niessner/VoxelHashing)｜[独立详情](../../wiki/entities/repo-niessner-voxelhashing.md)
- [NVIDIA-ISAAC-ROS/isaac_ros_nvblox](https://github.com/NVIDIA-ISAAC-ROS/isaac_ros_nvblox)｜[独立详情](../../wiki/entities/isaac-ros-nvblox.md)
- [nvidia-isaac/nvblox](https://github.com/nvidia-isaac/nvblox)｜[独立详情](../../wiki/entities/repo-nvidia-isaac-nvblox.md)
- [OctoMap/octomap](https://github.com/OctoMap/octomap)｜[独立详情](../../wiki/entities/repo-octomap-octomap.md)
- [zhujun3753/i-octree](https://github.com/zhujun3753/i-octree)｜[独立详情](../../wiki/entities/repo-zhujun3753-i-octree.md)

### 13. 🚗 自动驾驶（6 项）

- [ApolloAuto/apollo](https://github.com/ApolloAuto/apollo)｜[独立详情](../../wiki/entities/repo-apolloauto-apollo.md)
- [Arlo0o/StereoScene](https://github.com/Arlo0o/StereoScene)｜[独立详情](../../wiki/entities/repo-arlo0o-stereoscene.md)
- [carla-simulator/carla](https://github.com/carla-simulator/carla)｜[独立详情](../../wiki/entities/carla.md)
- [JOP-Lee/READ](https://github.com/JOP-Lee/READ)｜[独立详情](../../wiki/entities/repo-jop-lee-read.md)
- [MCZhi/Driving-IRL-NGSIM](https://github.com/MCZhi/Driving-IRL-NGSIM)｜[独立详情](../../wiki/entities/repo-mczhi-driving-irl-ngsim.md)
- [NVlabs/X-MOBILITY](https://github.com/NVlabs/X-MOBILITY)｜[独立详情](../../wiki/entities/repo-nvlabs-x-mobility.md)

### 14. 👀 感知 / 计算机视觉 (检测/跟踪/姿态/光流)（22 项）

- [aCodeDog/OmniPerception](https://github.com/aCodeDog/OmniPerception)｜[独立详情](../../wiki/entities/repo-acodedog-omniperception.md)
- [Ahmednull/L2CS-Net](https://github.com/Ahmednull/L2CS-Net)｜[独立详情](../../wiki/entities/repo-ahmednull-l2cs-net.md)
- [AIDajiangtang/Superpoint-LightGlue-Image-Stiching](https://github.com/AIDajiangtang/Superpoint-LightGlue-Image-Stiching)｜[独立详情](../../wiki/entities/repo-aidajiangtang-superpoint-lightglue-image-stiching.md)
- [aipiano/guided-filter-point-cloud-denoise](https://github.com/aipiano/guided-filter-point-cloud-denoise)｜[独立详情](../../wiki/entities/repo-aipiano-guided-filter-point-cloud-denoise.md)
- [AnjieCheng/SpatialRGPT](https://github.com/AnjieCheng/SpatialRGPT)｜[独立详情](../../wiki/entities/repo-anjiecheng-spatialrgpt.md)
- [apple/ml-fastvlm](https://github.com/apple/ml-fastvlm)｜[独立详情](../../wiki/entities/repo-apple-ml-fastvlm.md)
- [apple/ml-hugs](https://github.com/apple/ml-hugs)｜[独立详情](../../wiki/entities/repo-apple-ml-hugs.md)
- [CMU-Perceptual-Computing-Lab/openpose](https://github.com/CMU-Perceptual-Computing-Lab/openpose)｜[独立详情](../../wiki/entities/repo-cmu-perceptual-computing-lab-openpose.md)
- [cvg/LightGlue](https://github.com/cvg/LightGlue)｜[独立详情](../../wiki/entities/repo-cvg-lightglue.md)
- [deepinsight/insightface](https://github.com/deepinsight/insightface)｜[独立详情](../../wiki/entities/repo-deepinsight-insightface.md)
- [drinkingcoder/FlowFormer-Official](https://github.com/drinkingcoder/FlowFormer-Official)｜[独立详情](../../wiki/entities/repo-drinkingcoder-flowformer-official.md)
- [LMD0311/PointMamba](https://github.com/LMD0311/PointMamba)｜[独立详情](../../wiki/entities/repo-lmd0311-pointmamba.md)
- [MCG-NJU/MixFormer](https://github.com/MCG-NJU/MixFormer)｜[独立详情](../../wiki/entities/repo-mcg-nju-mixformer.md)
- [MCG-NKU/AMT](https://github.com/MCG-NKU/AMT)｜[独立详情](../../wiki/entities/repo-mcg-nku-amt.md)
- [mikel-brostrom/boxmot](https://github.com/mikel-brostrom/boxmot)｜[独立详情](../../wiki/entities/repo-mikel-brostrom-boxmot.md)
- [NirAharon/BoT-SORT](https://github.com/NirAharon/BoT-SORT)｜[独立详情](../../wiki/entities/repo-niraharon-bot-sort.md)
- [princeton-vl/RAFT-Stereo](https://github.com/princeton-vl/RAFT-Stereo)｜[独立详情](../../wiki/entities/repo-princeton-vl-raft-stereo.md)
- [switchablenorms/DeepFashion2](https://github.com/switchablenorms/DeepFashion2)｜[独立详情](../../wiki/entities/repo-switchablenorms-deepfashion2.md)
- [THU-MIG/yolov10](https://github.com/THU-MIG/yolov10)｜[独立详情](../../wiki/entities/repo-thu-mig-yolov10.md)
- [XiaoyuShi97/FlowFormerPlusPlus](https://github.com/XiaoyuShi97/FlowFormerPlusPlus)｜[独立详情](../../wiki/entities/repo-xiaoyushi97-flowformerplusplus.md)
- [yformer/EfficientSAM](https://github.com/yformer/EfficientSAM)｜[独立详情](../../wiki/entities/repo-yformer-efficientsam.md)
- [zylinzy/GazeHTA](https://github.com/zylinzy/GazeHTA)｜[独立详情](../../wiki/entities/repo-zylinzy-gazehta.md)

### 15. 🎮 仿真平台 / Simulators（8 项）

- [cyberbotics/webots](https://github.com/cyberbotics/webots)｜[独立详情](../../wiki/entities/webots.md)
- [Genesis-Embodied-AI/genesis-world](https://github.com/Genesis-Embodied-AI/genesis-world)｜[独立详情](../../wiki/entities/genesis-sim.md)
- [isaac-sim/IsaacLab-Arena](https://github.com/isaac-sim/IsaacLab-Arena)｜[独立详情](../../wiki/entities/isaac-lab-arena.md)
- [isaac-sim/IsaacSim](https://github.com/isaac-sim/IsaacSim)｜[独立详情](../../wiki/entities/isaac-sim.md)
- [mani-skill/ManiSkill](https://github.com/mani-skill/ManiSkill)｜[独立详情](../../wiki/entities/repo-mani-skill-maniskill.md)
- [mujocolab/mjlab](https://github.com/mujocolab/mjlab)｜[独立详情](../../wiki/entities/mjlab.md)
- [NVlabs/ProtoMotions](https://github.com/NVlabs/ProtoMotions)｜[独立详情](../../wiki/entities/protomotions.md)
- [pal-robotics/tiago_simulation](https://github.com/pal-robotics/tiago_simulation)｜[独立详情](../../wiki/entities/repo-pal-robotics-tiago-simulation.md)

### 16. 🌐 World Model & 序列模型 (SSM)（7 项）

- [dreamzero0/dreamzero](https://github.com/dreamzero0/dreamzero)｜[独立详情](../../wiki/entities/paper-notebook-dreamzero-world-action-models-are-zero-shot-poli.md)
- [leggedrobotics/robotic_world_model](https://github.com/leggedrobotics/robotic_world_model)｜[独立详情](../../wiki/entities/paper-sa-2504-16680-rwm-o-offline-robotic-world-model-learning-robot.md)
- [nvidia-cosmos/cosmos-predict2.5](https://github.com/nvidia-cosmos/cosmos-predict2.5)｜[独立详情](../../wiki/entities/paper-sa-2511-00062-world-simulation-with-video-foundation-models-fo.md)
- [NVIDIA/cosmos](https://github.com/NVIDIA/cosmos)｜[独立详情](../../wiki/entities/nvidia-cosmos.md)
- [state-spaces/mamba](https://github.com/state-spaces/mamba)｜[独立详情](../../wiki/entities/repo-state-spaces-mamba.md)
- [state-spaces/s4](https://github.com/state-spaces/s4)｜[独立详情](../../wiki/entities/repo-state-spaces-s4.md)
- [thu-ml/Motus](https://github.com/thu-ml/Motus)｜[独立详情](../../wiki/entities/paper-sa-2512-13030-motus-a-unified-latent-action-world-model.md)

### 17. 🧰 机器人工具 / 库 / SDK（13 项）

- [anassinator/ilqr](https://github.com/anassinator/ilqr)｜[独立详情](../../wiki/entities/repo-anassinator-ilqr.md)
- [CVHub520/X-AnyLabeling](https://github.com/CVHub520/X-AnyLabeling)｜[独立详情](../../wiki/entities/repo-cvhub520-x-anylabeling.md)
- [fzi-forschungszentrum-informatik/cartesian_controllers](https://github.com/fzi-forschungszentrum-informatik/cartesian_controllers)｜[独立详情](../../wiki/entities/repo-fzi-forschungszentrum-informatik-cartesian-controllers.md)
- [geographiclib/geographiclib](https://github.com/geographiclib/geographiclib)｜[独立详情](../../wiki/entities/repo-geographiclib-geographiclib.md)
- [google-deepmind/mujoco_mpc](https://github.com/google-deepmind/mujoco_mpc)｜[独立详情](../../wiki/entities/repo-google-deepmind-mujoco-mpc.md)
- [HansZ8/RoboJuDo](https://github.com/HansZ8/RoboJuDo)｜[独立详情](../../wiki/entities/repo-hansz8-robojudo.md)
- [MichaelGrupp/evo](https://github.com/MichaelGrupp/evo)｜[独立详情](../../wiki/entities/repo-michaelgrupp-evo.md)
- [NVlabs/curobo](https://github.com/NVlabs/curobo)｜[独立详情](../../wiki/entities/curobo.md)
- [onnx/onnx](https://github.com/onnx/onnx)｜[独立详情](../../wiki/entities/onnx.md)
- [OpenLegged/URDF-Studio](https://github.com/OpenLegged/URDF-Studio)｜[独立详情](../../wiki/entities/urdf-studio.md)
- [petercorke/robotics-toolbox-python](https://github.com/petercorke/robotics-toolbox-python)｜[独立详情](../../wiki/entities/robotics-toolbox-python.md)
- [vietanhdev/anylabeling](https://github.com/vietanhdev/anylabeling)｜[独立详情](../../wiki/entities/repo-vietanhdev-anylabeling.md)
- [wandb/wandb](https://github.com/wandb/wandb)｜[独立详情](../../wiki/entities/repo-wandb-wandb.md)

### 18. 🤖 ROS / 驱动 / 集成包（4 项）

- [anujjain-dev/unitree-go2-ros2](https://github.com/anujjain-dev/unitree-go2-ros2)｜[独立详情](../../wiki/entities/repo-anujjain-dev-unitree-go2-ros2.md)
- [realsenseai/meta-intel-realsense](https://github.com/realsenseai/meta-intel-realsense)｜[独立详情](../../wiki/entities/repo-realsenseai-meta-intel-realsense.md)
- [ros-drivers/usb_cam](https://github.com/ros-drivers/usb_cam)｜[独立详情](../../wiki/entities/repo-ros-drivers-usb-cam.md)
- [ros/meta-ros](https://github.com/ros/meta-ros)｜[独立详情](../../wiki/entities/repo-ros-meta-ros.md)

### 19. 🧠 LLM / Agent / AI Coding 工具（10 项）

- [abhigyanpatwari/GitNexus](https://github.com/abhigyanpatwari/GitNexus)｜[独立详情](../../wiki/entities/repo-abhigyanpatwari-gitnexus.md)
- [browser-use/browser-use](https://github.com/browser-use/browser-use)｜[独立详情](../../wiki/entities/repo-browser-use-browser-use.md)
- [cmjang/mjlab-skillkit](https://github.com/cmjang/mjlab-skillkit)｜[独立详情](../../wiki/entities/repo-cmjang-mjlab-skillkit.md)
- [farion1231/cc-switch](https://github.com/farion1231/cc-switch)｜[独立详情](../../wiki/entities/repo-farion1231-cc-switch.md)
- [Fission-AI/OpenSpec](https://github.com/Fission-AI/OpenSpec)｜[独立详情](../../wiki/entities/repo-fission-ai-openspec.md)
- [HKUDS/DeepCode](https://github.com/HKUDS/DeepCode)｜[独立详情](../../wiki/entities/repo-hkuds-deepcode.md)
- [HKUDS/OpenHarness](https://github.com/HKUDS/OpenHarness)｜[独立详情](../../wiki/entities/repo-hkuds-openharness.md)
- [larksuite/cli](https://github.com/larksuite/cli)｜[独立详情](../../wiki/entities/repo-larksuite-cli.md)
- [openclaw/openclaw](https://github.com/openclaw/openclaw)｜[独立详情](../../wiki/entities/openclaw.md)
- [toon-format/toon](https://github.com/toon-format/toon)｜[独立详情](../../wiki/entities/repo-toon-format-toon.md)

### 20. 📊 时间序列 / 金融预测（3 项）

- [moyuweiqing/A-stock-prediction-algorithm-based-on-machine-learning](https://github.com/moyuweiqing/A-stock-prediction-algorithm-based-on-machine-learning)｜[独立详情](../../wiki/entities/repo-moyuweiqing-a-stock-prediction-algorithm-based-on-machine-learning.md)
- [yangwohenmai/LSTM](https://github.com/yangwohenmai/LSTM)｜[独立详情](../../wiki/entities/repo-yangwohenmai-lstm.md)
- [yangwohenmai/TimeSeriesForecasting](https://github.com/yangwohenmai/TimeSeriesForecasting)｜[独立详情](../../wiki/entities/repo-yangwohenmai-timeseriesforecasting.md)

### 21. 📚 学习资源 / 教程 / Awesome List（30 项）

- [aCodeDog/awesome-loco-manipulation](https://github.com/aCodeDog/awesome-loco-manipulation)｜[独立详情](../../wiki/entities/repo-acodedog-awesome-loco-manipulation.md)
- [agilexrobotics/Agilex-College](https://github.com/agilexrobotics/Agilex-College)｜[独立详情](../../wiki/entities/repo-agilexrobotics-agilex-college.md)
- [ashishpatel26/500-AI-Machine-learning-Deep-learning-Computer-vision-NLP-Projects-with-code](https://github.com/ashishpatel26/500-AI-Machine-learning-Deep-learning-Computer-vision-NLP-Projects-with-code)｜[独立详情](../../wiki/entities/repo-ashishpatel26-500-ai-machine-learning-deep-learning-computer-vision-nlp-projects-with-code.md)
- [balloonwj/CppGuide](https://github.com/balloonwj/CppGuide)｜[独立详情](../../wiki/entities/repo-balloonwj-cppguide.md)
- [CHH3213/chhRobotics_CPP](https://github.com/CHH3213/chhRobotics_CPP)｜[独立详情](../../wiki/entities/repo-chh3213-chhrobotics-cpp.md)
- [datawhalechina/easy-rl](https://github.com/datawhalechina/easy-rl)｜[独立详情](../../wiki/entities/repo-datawhalechina-easy-rl.md)
- [datawhalechina/happy-llm](https://github.com/datawhalechina/happy-llm)｜[独立详情](../../wiki/entities/happy-llm.md)
- [Ewenwan/MVision](https://github.com/Ewenwan/MVision)｜[独立详情](../../wiki/entities/repo-ewenwan-mvision.md)
- [Ewenwan/UCL-DeepReinforcementLearning](https://github.com/Ewenwan/UCL-DeepReinforcementLearning)｜[独立详情](../../wiki/entities/repo-ewenwan-ucl-deepreinforcementlearning.md)
- [gaiyi7788/awesome-legged-locomotion-learning](https://github.com/gaiyi7788/awesome-legged-locomotion-learning)｜[独立详情](../../wiki/entities/awesome-legged-locomotion-learning.md)
- [google-research/tuning_playbook](https://github.com/google-research/tuning_playbook)｜[独立详情](../../wiki/entities/repo-google-research-tuning-playbook.md)
- [IRVING-L/Algorithm_fromBilibili](https://github.com/IRVING-L/Algorithm_fromBilibili)｜[独立详情](../../wiki/entities/repo-irving-l-algorithm-frombilibili.md)
- [jonyzhang2023/awesome-embodied-vla-va-vln](https://github.com/jonyzhang2023/awesome-embodied-vla-va-vln)｜[独立详情](../../wiki/entities/repo-jonyzhang2023-awesome-embodied-vla-va-vln.md)
- [kaieye/2022-Machine-Learning-Specialization](https://github.com/kaieye/2022-Machine-Learning-Specialization)｜[独立详情](../../wiki/entities/repo-kaieye-2022-machine-learning-specialization.md)
- [Kedreamix/Awesome-Talking-Head-Synthesis](https://github.com/Kedreamix/Awesome-Talking-Head-Synthesis)｜[独立详情](../../wiki/entities/repo-kedreamix-awesome-talking-head-synthesis.md)
- [Light-City/CPlusPlusThings](https://github.com/Light-City/CPlusPlusThings)｜[独立详情](../../wiki/entities/repo-light-city-cplusplusthings.md)
- [LiZhengXiao99/Navigation-Learning](https://github.com/LiZhengXiao99/Navigation-Learning)｜[独立详情](../../wiki/entities/repo-lizhengxiao99-navigation-learning.md)
- [Lordog/dive-into-llms](https://github.com/Lordog/dive-into-llms)｜[独立详情](../../wiki/entities/repo-lordog-dive-into-llms.md)
- [Ly0n/awesome-robotic-tooling](https://github.com/Ly0n/awesome-robotic-tooling)｜[独立详情](../../wiki/entities/repo-ly0n-awesome-robotic-tooling.md)
- [mlabonne/llm-course](https://github.com/mlabonne/llm-course)｜[独立详情](../../wiki/entities/repo-mlabonne-llm-course.md)
- [MrNeRF/awesome-3D-gaussian-splatting](https://github.com/MrNeRF/awesome-3D-gaussian-splatting)｜[独立详情](../../wiki/entities/painode-002-awesome3dgaussiansplatting.md)
- [nebula-beta/SLAM-Jobs](https://github.com/nebula-beta/SLAM-Jobs)｜[独立详情](../../wiki/entities/repo-nebula-beta-slam-jobs.md)
- [NTUMARS/Awesome-World-Model-for-Robotics-Policy](https://github.com/NTUMARS/Awesome-World-Model-for-Robotics-Policy)｜[独立详情](../../wiki/entities/repo-ntumars-awesome-world-model-for-robotics-policy.md)
- [RussTedrake/underactuated](https://github.com/RussTedrake/underactuated)｜[独立详情](../../wiki/entities/repo-russtedrake-underactuated.md)
- [ShangtongZhang/reinforcement-learning-an-introduction](https://github.com/ShangtongZhang/reinforcement-learning-an-introduction)｜[独立详情](../../wiki/entities/repo-shangtongzhang-reinforcement-learning-an-introduction.md)
- [simoninithomas/Deep_reinforcement_learning_Course](https://github.com/simoninithomas/Deep_reinforcement_learning_Course)｜[独立详情](../../wiki/entities/repo-simoninithomas-deep-reinforcement-learning-course.md)
- [TianxingChen/Embodied-AI-Guide](https://github.com/TianxingChen/Embodied-AI-Guide)｜[独立详情](../../wiki/entities/lumina-embodied.md)
- [ts-flake/d2lrobot](https://github.com/ts-flake/d2lrobot)｜[独立详情](../../wiki/entities/repo-ts-flake-d2lrobot.md)
- [udacity/deep-reinforcement-learning](https://github.com/udacity/deep-reinforcement-learning)｜[独立详情](../../wiki/entities/repo-udacity-deep-reinforcement-learning.md)
- [zhouyong1234/SLAM-All-In-One](https://github.com/zhouyong1234/SLAM-All-In-One)｜[独立详情](../../wiki/entities/slam-all-in-one-zhouyong1234.md)

### 22. ❓ 其他 / 待分类（2 项）

- [amazon-far/holosoma](https://github.com/amazon-far/holosoma)｜[独立详情](../../wiki/entities/holosoma.md)
- [guanboang/PoloMan](https://github.com/guanboang/PoloMan)｜[独立详情](../../wiki/entities/repo-guanboang-poloman.md)
