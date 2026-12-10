---
type: entity
status: complete
project_id: repo-yanjieze-gmr
updated: '2026-12-10'
tags:
- repo
- github
summary: YanjieZe/GMR 的独立仓库级详情；梳理 General Motion Retargeting 基于 MuJoCo 与 Mink/DAQP 的 CPU 实时人体-人形机器人动作重定向架构、IK 映射配置及多数据源入口。
code: https://github.com/YanjieZe/GMR
repository_owner: YanjieZe
original:
- ../../sources/repos/repo-yanjieze-gmr.md
sources:
- ../../sources/repos/repo-yanjieze-gmr.md
related:
- ../methods/whole-body-motion-tracking.md
- ../methods/robot-policy-learning.md
---

# GMR 仓库详情 | YanjieZe/GMR

## 一句话定义

`YanjieZe/GMR`（General Motion Retargeting，ICRA 2026）是一个在 CPU 上将 SMPL-X、BVH、OptiTrack FBX 与单目视频等多种人体动作数据实时重定向到十余款人形机器人的全身逆运动学工具包（也是 TWIST/TWIST2 遥操系统的重定向后端）。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| IK | Inverse Kinematics | 逆运动学，GMR 基于 `mink` 库与 QP 求解器逐帧求解满足关节限位的机器人姿态 |
| MJCF | MuJoCo XML Modeling Format | MuJoCo 机器人物理描述文件，GMR 直接加载各机型的 `.xml` 而非必需 URDF |
| SMPL-X | Skinned Multi-Person Linear - Expressive | 参数化人体网格与骨架模型格式，常用于 AMASS/OMOMO 动作数据集 |
| BVH | Biovision Hierarchy | 常见光学/惯性动捕骨架动作文件格式（如 LAFAN1、Nokov 与 Xsens） |

## 为什么重要

在人形机器人全身运动追踪（Whole-Body Motion Tracking）与实时遥操作训练中，不同人类动捕数据集与不同自由度人形机器人之间的连杆尺寸、关节序与坐标系差异极大，手工调参耗时且易发生脚滑或自碰撞。GMR 将身高比例缩放、局部旋转/位置偏置与基于 Mink/DAQP 的两阶段任务加权 IK 统一在纯 JSON 配置与标准 MJCF 资产上，既可用于离线批量生成 RL 策略训练动作集（`.pkl`/`.csv`），也能作为 TWIST 等系统的低延迟在线遥操前端。

## 核心机制与资料入口

仓库默认分支为 `master`（`pyproject.toml` 版本 `0.2.0`，MIT 协议），核心代码组织如下：

1. **核心重定向引擎（`general_motion_retargeting/motion_retarget.py`）**：
   - `GeneralMotionRetargeting` 根据 `tgt_robot` 从 `ROBOT_XML_DICT` 加载 MuJoCo `MjModel`，提取 DoF、Body 与 Actuator 映射，并读取 `IK_CONFIG_DICT[src_human][tgt_robot]` 指向的 JSON 配置。
   - 按 `actual_human_height / human_height_assumption` 等比例调整 `human_scale_table`；通过 `setup_retarget_configuration()` 初始化 `mink.Configuration`，从 `ik_match_table1` 与 `ik_match_table2` 解析 `mink.FrameTask`（位置权重、姿态权重、局部位置偏移与四元数旋转偏置 `wxyz`），并附加 `mink.ConfigurationLimit` 与可选 `mink.VelocityLimit`（默认 `3*pi`）。
   - 支持接地偏置调整（`offset_human_data_to_ground` / `apply_ground_offset`）与 `daqp`（默认）等 QP 求解器执行多步 IK 迭代。
2. **多源动作输入与批量脚本（`scripts/`、`general_motion_retargeting/utils/`）**：
   - `scripts/smplx_to_robot.py` 与 `smplx_to_robot_dataset.py` 处理 AMASS/OMOMO SMPL-X `.npz` 数据；
   - `bvh_to_robot.py`、`xsens_bvh_to_robot.py`、`fbx_offline_to_robot.py`、`optitrack_to_robot.py`、`gvhmr_to_robot.py` 与 `xsens_live_streaming.py` 分别对接 BVH、OptiTrack FBX、单目视频 GVHMR 与实时动捕流；
   - `scripts/batch_gmr_pkl_to_csv.py` 支持把标准 GMR `.pkl`（含 `fps`、`root_pos`、`root_rot`、`dof_pos`）批量转为 CSV 供下游控制器使用。
3. **可视化与多机器人资产（`assets/`、`robot_motion_viewer.py`）**：
   - 涵盖 `unitree_g1`（含灵巧手版）、`unitree_h1`/`h1_2`/`h2`、`booster_t1`/`k1`、`pnd_adam_lite`、`fourier_gr3`/`n1`、`kuavo_s45`、`galaxea_r1pro` 等十余款机型 MJCF；`RobotMotionViewer` 支持 MuJoCo 实时播放与 `--record_video` 导出 MP4。

### 动作重定向流程

```mermaid
flowchart LR
    A["多源人体动作 (SMPL-X / BVH / FBX / GVHMR / 实时流)"] --> B["身高自适应缩放与局部偏置对齐"]
    B --> C["读取 JSON IK 配置 (ik_match_table1 / 2) 与机器人 MJCF"]
    C --> D["Mink FrameTask + DAQP 求解器 (含关节/速度限位)"]
    D --> E["输出机器人位姿 (root_pos, root_rot, dof_pos)"]
    E --> F["RobotMotionViewer 渲染录屏 / 导出 .pkl 或 .csv"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant CLI as "scripts/smplx_to_robot.py"
    participant Loader as "utils.smpl (load_smplx_file)"
    participant GMR as "GeneralMotionRetargeting (motion_retarget.py)"
    participant Mink as "mink (Configuration / FrameTask / DAQP)"
    participant Viewer as "RobotMotionViewer"

    CLI->>Loader: 加载 SMPL-X 轨迹与人体模型，对齐至 tgt_fps=30
    Loader-->>CLI: 返回 smplx_data_frames 与 actual_human_height
    CLI->>GMR: 初始化 GeneralMotionRetargeting(src_human, tgt_robot, height)
    GMR->>Mink: 加载 MjModel 与 ik_configs JSON，创建 FrameTask 与 Limit
    CLI->>Viewer: 初始化 RobotMotionViewer(robot_type, motion_fps)
    loop 逐帧遍历 smplx_data_frames[i]
        CLI->>GMR: retarget.retarget(smplx_data)
        GMR->>Mink: 缩放/偏置人体目标并调用 QP 求解关节角度 qpos
        Mink-->>CLI: 返回 qpos (root_pos, root_rot, dof_pos)
        CLI->>Viewer: step() 更新 MuJoCo 画面并可选录屏/缓存
    end
    CLI->>CLI: 若指定 --save_path，将 root_rot 转为 xyzw 后保存 .pkl
```

> 图依据：`pyproject.toml`、`CLAUDE.md`、`DOC.md`、`general_motion_retargeting/motion_retarget.py`、`general_motion_retargeting/data_loader.py` 与 `scripts/smplx_to_robot.py` 源码。

## 工程实践

- **旋转顺序差异（细节关键）**：内部 `qpos` 与 `ik_configs` 偏置四元数（见 `DOC.md` 与 `motion_retarget.py`）使用 **scalar-first (`wxyz`)** 顺序，而 `smplx_to_robot.py` 保存 `.pkl` 时将 `root_rot` 转为 **`xyzw`**（`data_loader.py` 读取时再切回 `wxyz`），对接下游 RL 仓库时务必核对四元数分量顺序。
- **外部体模型与可选依赖**：运行 SMPL-X 流程前需按要求在 `assets/body_models/smplx/` 放置 SMPL-X 人体模型文件；部分机型（如 `unitree_h2`）仅提供 MJCF 而不提供 URDF，故 `scripts/vis_robot_urdf.py` 不适用，应直接使用 MuJoCo 流程；使用 XRoboToolkit 实时推流需额外安装 `xrobotoolkit_sdk`。

## 局限

本文档是对上游提交 `25f56db79a` 的静态源码与配置文件核对，并非实时帧率测试或重定向质量评估报告。未在本地安装 `mink`/`daqp`/`smplx` 运行重定向脚本，且上游 `TEST_MOTIONS.md` 本身亦记录了少数高难度躺在地面或剧烈扭转动作在特定机型上仍会出现抖动或手腕异常的问题。

## 关联页面

- [whole-body-motion-tracking](../methods/whole-body-motion-tracking.md)
- [robot-policy-learning](../methods/robot-policy-learning.md)

## 参考来源

- [上游 GitHub](https://github.com/YanjieZe/GMR)
- [核对的 README](https://github.com/YanjieZe/GMR/blob/25f56db79ac411258b377b6d4ccba0c8ff3372ac/README.md)
- [核心重定向类 motion_retarget.py](https://github.com/YanjieZe/GMR/blob/25f56db79ac411258b377b6d4ccba0c8ff3372ac/general_motion_retargeting/motion_retarget.py)
- [SMPL-X 重定向入口 smplx_to_robot.py](https://github.com/YanjieZe/GMR/blob/25f56db79ac411258b377b6d4ccba0c8ff3372ac/scripts/smplx_to_robot.py)
- [IK 配置说明 DOC.md](https://github.com/YanjieZe/GMR/blob/25f56db79ac411258b377b6d4ccba0c8ff3372ac/DOC.md)
- [档案与版本信息](../../sources/repos/repo-yanjieze-gmr.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
