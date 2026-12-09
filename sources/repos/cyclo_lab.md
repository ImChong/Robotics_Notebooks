# cyclo_lab（ROBOTIS Isaac Lab RL/IL）

> 来源归档

- **核对范围：** 固定 [d0f66f43](https://github.com/ROBOTIS-GIT/cyclo_lab/tree/d0f66f439b6c16cf10a2238c937e5183ff9a15f5)：完整 README 的安装、OMY/FFW、Sim2Sim、Sim2Real、Mimic 数据示例及许可；逐项核对 RSL-RL train、Zenoh bringup、OMY 预测入口。未运行模型。
- **通读：** 已完成
- **标题：** cyclo_lab
- **类型：** repo
- **链接：** https://github.com/ROBOTIS-GIT/cyclo_lab
- **机构：** 乐百机器人（ROBOTIS）
- **Stars：** ~136（2026-08）
- **许可：** Apache-2.0
- **Topics：** imitation-learning, isaaclab, isaacsim, reinforcement-learning, sim2real, robotis
- **入库日期：** 2026-08-07
- **一句话说明：** 基于 Isaac Lab 的 ROBOTIS 官方 RL/IL 教程仓：OMY / FFW-BG2 等任务、Isaac Lab Mimic、Sim2Real DDS bringup；当前核对 Isaac Sim 6.2 / Lab 3.0。
- **沉淀到 wiki：** [cyclo-lab](../../wiki/entities/cyclo-lab.md)

---

## 核心定位

厂商官方 Isaac Lab 扩展（`source/cyclo_lab`），历史镜像为 Isaac Sim 5.1.0 / Lab 2.3；固定提交改为 Isaac Sim 6.2.0 / Lab 3.0.0。通信示例分 DDS 与 Zenoh，按脚本区分。

### 示例任务（README）

| 范式 | Gym / 任务名 | 说明 |
|------|--------------|------|
| RL | `Cyclo-Reach-OMY-v0` / `Cyclo-Lift-Cube-OMY-v0` / `Cyclo-Open-Drawer-OMY-v0` | OMY 臂 |
| RL | `Cyclo-Reach-FFW-BG2-v0` | AI Worker FFW-BG2 |
| IL | `Cyclo-Stack-Cube-OMY-IK-Rel-v0` (+ Mimic) | 录制 → annotate → generate → robomimic BC |
| IL | `Cyclo-PickPlace-FFW-BG2-IK-Rel-v0` | FFW pick-place + cameras |

训练入口：`scripts/reinforcement_learning/rsl_rl|rl_games|sb3|skrl/`；IL：`scripts/imitation_learning/`；Sim2Real：`scripts/sim2real/`（含 `sh5_dds_bringup.py`、OMY reach 推理、IsaacLab→LeRobot 转换）。

真机 bringup 依赖 [open_manipulator](https://github.com/ROBOTIS-GIT/open_manipulator) / [ai_worker](https://github.com/ROBOTIS-GIT/ai_worker)；采集训练侧指 [physical_ai_tools](https://github.com/ROBOTIS-GIT/physical_ai_tools)。

---

## 开源状态

**已开源** — Apache-2.0；可运行训练/播放/Sim2Real 脚本齐全。

---

## 对 wiki 的映射

- **wiki/entities/cyclo-lab.md**（新建）— 与 unitree_rl_lab / deeprobotics-rl-training / DDT_Lab 厂商 Lab 对照
- **wiki/entities/robot-lab.md** — 社区多厂商扩展对照

## 2026-12-09 核对补记

旧笔记内 5.1/2.3 是历史配置；当前提交要求 Isaac Sim 6.2.0、Python 3.12 与固定的 Isaac Lab 3.0.0 子模块，后者提交 e3f7d9ff。桥接时序按当前 Linux 仿真示例核对。
