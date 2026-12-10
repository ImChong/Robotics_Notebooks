---
type: entity
status: complete
project_id: repo-hust-3w-gmr-autoik
updated: '2026-12-10'
tags:
- repo
- github
summary: HUST-3W/GMR_autoik 的独立仓库级详情；在 GMR 通用人形动作重定向框架上新增 T-pose 关键点映射与 IK-CONFIG 自动生成工具的分支仓库。
code: https://github.com/HUST-3W/GMR_autoik
repository_owner: HUST-3W
original:
- ../../sources/repos/repo-hust-3w-gmr-autoik.md
sources:
- ../../sources/repos/repo-hust-3w-gmr-autoik.md
related:
- ../methods/whole-body-motion-tracking.md
- ../methods/robot-policy-learning.md
---

# GMR_autoik 仓库详情 | HUST-3W/GMR_autoik

## 一句话定义

`HUST-3W/GMR_autoik` 是在通用动作重定向框架 `YanjieZe/GMR` 基础上新增 `IK-CONFIG` 自动标定功能的分支仓库，利用 Mink + MuJoCo 在 CPU 上将人体动捕（BVH/SMPL-X）实时重定向至多款人形机器人，并自动求解机器人适配缩放系数与局部坐标偏移。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| GMR | General Motion Retargeting | 通用动作重定向框架，支持多种人体数据格式到异构人形机器人的实时映射 |
| IK | Inverse Kinematics | 逆运动学，本库使用基于 MuJoCo 的 `mink` 库与 `daqp` 求解器执行两阶段求解 |
| FK | Forward Kinematics | 正向运动学，本库 `MuJoCoFK` / `KinematicsModel` 用于计算 T-pose 下的连杆位姿 |
| SMPL-X | Skinned Multi-Person Linear - eXpressive | 参数化人体网格模型，AMASS/OMOMO 等人体动捕数据集的主要输入格式 |

## 为什么重要

将新研发或非标构造的人形机器人接入动作重定向管线时，人工反复调试 `ik_configs/*.json` 中各连杆的比例缩放表（`human_scale_table`）、位置偏移（`pos_offset`）和四元数旋转偏移（`quat_offset`）十分耗时。`HUST-3W/GMR_autoik` 在保留原版 GMR 实时重定向核心的基础上，增加了 `ik_config_manager/` T-pose 自动对齐与参数优化工具，使得新增一款自定义人形机器人模型时的配置文件生成可以半自动化完成。

## 核心机制与资料入口

- **IK-CONFIG 自动生成（`ik_config_manager/`）**：用户预先准备机器人 T-pose 初始姿态 JSON（`pose_inits/*_tpose.json`）与基础连杆映射（`joint_match`）。执行 `generate_keypoint_mapping_bvh.py` 或 `generate_keypoint_mapping_smplx.py` 时，程序读取参考帧作为人体 T-pose，调用 `MuJoCoFK` 计算机器人正运动学连杆位置与旋转矩阵，随后依次运行 `optimize_human_scale_table` 优化各躯干缩放比例、`compute_quaternion_offsets` 计算关节局部朝向偏差、`compute_position_offsets` 计算局部平移偏差，最后通过 `write_all_data_to_ik` 写出新配置 JSON。
- **两阶段子步重定向（`general_motion_retargeting/motion_retarget.py`）**：`GeneralMotionRetargeting` 加载指定机器人的 MuJoCo XML 与 IK 配置后，根据实际身高与假设身高的比值放缩 `human_scale_table`，构造 `tasks1` 与 `tasks2` 两组 `mink.FrameTask` 追踪任务以及关节配置/速度限制。调用 `retarget(human_data, frame_dt_target=1/fps)` 时，在单帧时长内按 `model.opt.timestep` 执行多步 `mink.solve_ik`（默认 `daqp`、阻尼 `5e-1`）并积分更新 `qpos`，同时对子步广义速度加权平均输出 `avg_qvel`。
- **资产与批处理脚本（`assets/` & `scripts/`）**：`assets/` 包含 Unitree G1/H1/H1_2、Booster T1/K1、Berkeley Humanoid Lite、PNDbotics Adam_lite、AgiBot A2 等多型机器人模型文件；`scripts/smplx_to_robot.py`、`bvh_to_robot.py` 与 `vis_robot_motion.py` 提供重定向、速度一致性校验（`check_exported_root_velocities`）和 MuJoCo 可视化录屏入口。

### 项目流程

```mermaid
flowchart LR
  TP["准备 T-pose 初始姿态<br/>与初始 joint_match JSON"] --> AUTO["ik_config_manager 自动标定<br/>优化 human_scale / quat / pos 偏移"]
  AUTO --> CFG["生成目标机器人<br/>ik_config_out.json"]
  MOCAP["输入人体动捕数据<br/>(SMPL-X / BVH / FBX)"] --> GMR["GeneralMotionRetargeting<br/>缩放对齐与两阶段 Mink IK 求解"]
  CFG --> GMR
  GMR --> OUT["导出机器人轨迹 .pkl<br/>(qpos, avg_qvel) 并可视化/校验"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant CLI as "ik_config_manager / scripts CLI"
  participant FK as "MuJoCoFK & 优化工具"
  participant GMR as "GeneralMotionRetargeting"
  participant Mink as "mink.solve_ik (daqp)"
  participant MJ as "MuJoCo Configuration / Viewer"
  CLI->>GMR: "初始化 GMR(src_human, tgt_robot, actual_human_height)"
  GMR->>MJ: "mj.MjModel.from_xml_path 加载机器人 XML"
  opt "运行 generate_keypoint_mapping_bvh/smplx"
    CLI->>FK: "由 robot_qpos_init 计算机器人 T-pose 连杆位姿"
    FK->>FK: "依次优化 human_scale_table、quat_offsets、pos_offsets"
    FK-->>CLI: "写入更新后的 ik_config_out.json"
  end
  loop "逐帧动捕数据重定向"
    CLI->>GMR: "retarget(human_data, frame_dt_target)"
    GMR->>GMR: "update_targets() 缩放并施加偏移至 FrameTask"
    loop "子步累计至 frame_dt_target"
      GMR->>Mink: "mink.solve_ik(configuration, tasks, dt_k)"
      Mink-->>GMR: "返回关节速度 vel"
      GMR->>MJ: "configuration.integrate_inplace(vel, dt_k)"
    end
    GMR-->>CLI: "返回 (qpos, last_qvel, avg_qvel)"
  end
```

*图依据：基于 `general_motion_retargeting/motion_retarget.py`、`ik_config_manager/generate_keypoint_mapping_bvh.py` 与 `scripts/smplx_to_robot.py` 源码整理。*

## 工程实践

- **安装与额外依赖**：主包 `general_motion_retargeting` 要求 Python `>=3.10` 并依赖 `mink`、`mujoco`、`qpsolvers[proxqp]`、`smplx`、`redis[hiredis]` 等；`README.md` 指出使用 `ik_config_manager` 自动生成工具前需额外安装 `lxml` 和 `matplotlib`。
- **使用 SMPL-X 的前置条件与已记录问题**：`scripts/smplx_to_robot.py` 默认从 `assets/body_models` 读取 SMPL-X 人体参数模型（需自行按原版协议准备）；仓库 `TEST_MOTIONS.md` 也坦诚记录了部分困难 AMASS 动作（如躺卧姿态 `CMU/111/111_21` 右腕扭转及 `DanceDB` 序列抖动）尚待改进。

## 局限

- 本页是对提交 `cb218bea` 的静态源码核对，未执行重定向脚本、自动标定生成或 MuJoCo 可视化测试。
- `ik_config_manager` 的自动优化依赖预先设定准确的 T-pose 姿态 JSON（`*_tpose.json`）和初始关键点匹配（`joint_match`），并非完全无配置的全自动对齐；`scripts/smplx_to_robot.py` 中默认测试路径仍硬编码了原作者本机示例路径，运行时需显式传参覆写。

## 关联页面

- [whole-body-motion-tracking](../methods/whole-body-motion-tracking.md)
- [robot-policy-learning](../methods/robot-policy-learning.md)

## 参考来源

- [上游 GitHub](https://github.com/HUST-3W/GMR_autoik)
- [核对的 README](https://github.com/HUST-3W/GMR_autoik/blob/cb218beab3ab36ffae63215a3d1ffc10b28e9f12/README.md)
- [核心重定向器 motion_retarget.py](https://github.com/HUST-3W/GMR_autoik/blob/cb218beab3ab36ffae63215a3d1ffc10b28e9f12/general_motion_retargeting/motion_retarget.py)
- [BVH 映射生成 generate_keypoint_mapping_bvh.py](https://github.com/HUST-3W/GMR_autoik/blob/cb218beab3ab36ffae63215a3d1ffc10b28e9f12/ik_config_manager/generate_keypoint_mapping_bvh.py)
- [SMPL-X 转换入口 scripts/smplx_to_robot.py](https://github.com/HUST-3W/GMR_autoik/blob/cb218beab3ab36ffae63215a3d1ffc10b28e9f12/scripts/smplx_to_robot.py)
- [档案与版本信息](../../sources/repos/repo-hust-3w-gmr-autoik.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
