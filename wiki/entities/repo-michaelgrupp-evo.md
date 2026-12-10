---
type: entity
status: complete
project_id: repo-michaelgrupp-evo
updated: '2026-12-10'
tags:
- repo
- github
summary: MichaelGrupp/evo 的仓库级技术档案；Python 里程计与 SLAM 轨迹评测标准工具库，支持 APE/RPE 计算、多格式解析、SE(3)/Sim(3) 对齐与多结果汇总对比。
code: https://github.com/MichaelGrupp/evo
repository_owner: MichaelGrupp
original:
- ../../sources/repos/repo-michaelgrupp-evo.md
sources:
- ../../sources/repos/repo-michaelgrupp-evo.md
related:
- ../methods/engineering-simulation-workflow.md
- ../methods/robot-simulation-integration.md
---

# evo 仓库详情 | MichaelGrupp/evo

## 一句话定义

`MichaelGrupp/evo` 是用于评测与对比里程计及 SLAM 轨迹的通用 Python 工具包与命令行套件，原生支持 TUM、KITTI、EuRoC MAV 与 ROS/ROS 2 bag 轨迹格式。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| APE | Absolute Pose Error | 绝对位姿误差，通过 `evo_ape` 衡量估计轨迹与真值在全局对齐后的逐帧位姿偏差 |
| RPE | Relative Pose Error | 相对位姿误差，通过 `evo_rpe` 衡量固定时间/距离步长 `delta` 内的局部漂移 |
| SLAM | Simultaneous Localization and Mapping | 同步定位与建图，是 `evo` 评测误差与可视化轨迹的核心目标算法类别 |
| CLI | Command-Line Interface | 命令行工具入口，包含 `evo_ape`、`evo_rpe`、`evo_traj`、`evo_res` 等可执行命令 |

## 为什么重要

不同 SLAM/VO/LIO 算法与公开数据集（如 TUM RGB-D、KITTI、EuRoC、ROS bag）常采用异构轨迹格式与时间戳频率，手工对齐与尺度校正极易引入评测口径不一致。`evo` 提供了经过广泛社区验证的统一 CLI 与模块化 `core`/`tools` Python API，可自动完成时间戳同步、Umeyama SE(3)/Sim(3) 对齐、平面投影、误差统计及多算法对比表格/图表输出，是 SLAM 论文与工程回归评测的事实标准工具之一。

## 核心机制与资料入口

根据 `pyproject.toml`、`evo/cli/` 与 `evo/main_*.py` 源码，项目核心架构如下：
1. **CLI 分发与懒加载（`evo/cli/entry_points.py`）**：`pyproject.toml` 注册了 `evo_ape`、`evo_rpe`、`evo_traj`、`evo_res`、`evo_config`、`evo_ipython` 与 `evo` 七个入口。`handle_entry_point` 先导入轻量 `*_parser` 并触发 `argcomplete.autocomplete`，再按需导入重型计算模块 `evo.cli.<app>`（并支持 `--config` 合并 JSON 配置文件到全局 `SETTINGS`）。
2. **数据加载、过滤与同步（`evo/cli/ape.py` & `common_ape_rpe.py`）**：`common.load_trajectories` 统一解析 TUM、KITTI、EuRoC CSV 与基于 `rosbags`（无需安装完整 ROS 环境即可读取 ROS 1/2 bag 中的 `PoseStamped`、`TransformStamped`、`Odometry` 与 TF 消息）的轨迹为 `PosePath3D` 或 `PoseTrajectory3D`；随后执行降采样/过滤、时间范围裁剪与 `SyncMethod` 时间戳匹配。
3. **对齐与指标计算（`evo/main_ape.py` & `evo/main_rpe.py`）**：`ape()` 与 `rpe()` 支持 `align`（SE(3) 对齐）、`correct_scale`（Sim(3) 尺度对齐，用于单目 SLAM）、`align_origin` 及 `project_to_plane`（平面投影）；核心通过 `metrics.APE` 与 `metrics.RPE` 计算平移/旋转/全位姿误差，输出封装为 `Result` 对象供 `evo_res` 跨实验对比或导出。

### 项目流程

```mermaid
flowchart LR
    Input["轨迹文件 / ROS Bag (TUM / KITTI / EuRoC / rosbags)"] --> Load["common.load_trajectories 加载为 PoseTrajectory3D"]
    Load --> Filter["降采样 / 滤波与时间区间裁剪"]
    Filter --> Sync["SyncMethod 时间戳关联同步"]
    Sync --> Align["轨迹对齐 (SE(3) / Sim(3) 尺度 / 原点对齐)"]
    Align --> Metric["metrics.APE / metrics.RPE 误差计算"]
    Metric --> Out["结果汇总 (evo_res) / Matplotlib / Rerun 可视化"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant User as "用户 (CLI: evo_ape / evo_rpe)"
    participant Entry as "入口分发 (evo/cli/entry_points.py)"
    participant Cmd as "子命令执行 (evo/cli/ape.py)"
    participant Common as "加载同步 (common_ape_rpe.py)"
    participant Core as "核心计算 (evo/main_ape.py)"

    User->>Entry: "调用 evo_ape tum ref.txt est.txt -va -s"
    Entry->>Entry: "加载 ape_parser 并按需导入 evo.cli.ape"
    Entry->>Cmd: "调用 run(args)"
    Cmd->>Common: "load_trajectories 与 downsample_or_filter"
    Cmd->>Common: "PoseTrajectory3D.sync_with 按 SyncMethod 关联时间戳"
    Cmd->>Core: "调用 ape(traj_ref, traj_est, pose_relation, align, correct_scale)"
    Core->>Core: "traj_est.align 执行 SE(3)/Sim(3) 对齐并运行 metrics.APE"
    Core-->>Cmd: "返回 Result 统计对象"
    Cmd-->>User: "打印统计指标并生成图表或导出结果文件"
```

图依据：基于提交 `65146c5` 下的 `pyproject.toml`、`evo/cli/entry_points.py`、`evo/cli/ape.py`、`evo/main_ape.py` 与 `evo/main_rpe.py` 整理。

## 工程实践

- **Python 版本与可选扩展**：`pyproject.toml` 要求 `requires-python >= 3.11`，底层使用 `hatchling` 构建且核心依赖 `rosbags>=0.11.1,!=0.11.6`，无需本机安装 ROS 即可读取 ROS1/ROS2 bag；可选扩展包括 `[gui]`（`PyQt6`）、`[geo]`（`contextily` 地图底图）与 `[rerun]`（`rerun-sdk>=0.45.0`）。
- **单目与 2D 评测约定**：评测单目视觉 SLAM 时需注意启用 `-s`（`correct_scale`）配合 `-a`（`align`）做 Sim(3) 相似变换对齐；若评估平面移动机器人，可通过 `project_to_plane` 将 3D 轨迹投影至指定平面后再统计误差。
- **跨结果对比与演示脚本**：仓内 `test/run_all_demos.sh` 串行调用 `demos/traj_demo.sh`、`ape_demo.sh`、`rpe_demo.sh`、`res_demo.sh` 与 `latex_demo.sh`，适合本地快速熟悉命令行参数与 `--save_results` + `evo_res` 汇总工作流。

## 局限

- 本页是对固定提交 `65146c52ccaddef77dabd25a5a465c54a2694602` 的静态源码与构建配置核对，未实际安装 Python 包或运行 `test/run_all_demos.sh` 测试脚本。
- 仓库采用 `GPL-3.0` 开源协议（`LICENSE` 与 `pyproject.toml` 均声明），若将 `evo` 作为库直接链接集成进闭源商业软件需遵守 GPLv3 条款（通常推荐以独立 CLI 工具形式调用）。
- `evo` 依赖用户显式指定对齐方式与时间戳容差（`max_diff`），若未正确处理参考系外参标定或单目尺度对齐参数，可能产生失真误差读数。

## 关联页面

- [engineering-simulation-workflow](../methods/engineering-simulation-workflow.md)
- [robot-simulation-integration](../methods/robot-simulation-integration.md)

## 参考来源

- [上游 GitHub](https://github.com/MichaelGrupp/evo)
- [核对的 README](https://github.com/MichaelGrupp/evo/blob/65146c52ccaddef77dabd25a5a465c54a2694602/README.md)
- [CLI 入口分发 entry_points.py](https://github.com/MichaelGrupp/evo/blob/65146c52ccaddef77dabd25a5a465c54a2694602/evo/cli/entry_points.py)
- [APE 核心实现 main_ape.py](https://github.com/MichaelGrupp/evo/blob/65146c52ccaddef77dabd25a5a465c54a2694602/evo/main_ape.py)
- [档案与版本信息](../../sources/repos/repo-michaelgrupp-evo.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
