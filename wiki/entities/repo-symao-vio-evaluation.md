---
type: entity
status: complete
project_id: repo-symao-vio-evaluation
updated: '2026-12-10'
tags:
- repo
- github
summary: symao/vio_evaluation 的独立仓库级详情；在 EuRoC 数据集上批量运行并对比 VINS-Mono、S-MSCKF、ORB-SLAM2 与 SVO2 轨迹 ATE 与耗时的评测脚本库。
code: https://github.com/symao/vio_evaluation
repository_owner: symao
original:
- ../../sources/repos/repo-symao-vio-evaluation.md
sources:
- ../../sources/repos/repo-symao-vio-evaluation.md
related:
- ../methods/robot-state-estimation-workflow.md
- ../methods/lidar-odometry-fusion.md
---

# vio_evaluation 仓库详情 | symao/vio_evaluation

## 一句话定义

`symao/vio_evaluation` 是用于在 EuRoC MAV 数据集上统一调度、对齐并横向比较多种开源 VO / VSLAM / VIO 方案（VINS-Mono、S-MSCKF、ORB-SLAM2、SVO2 与自研 MSCKF）轨迹误差及运行耗时的 Python 评测脚本集合。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| VIO | Visual-Inertial Odometry | 视觉惯导里程计（如单目+IMU 的 VINS-Mono 与双目+IMU 的 S-MSCKF） |
| VSLAM | Visual Simultaneous Localization and Mapping | 视觉同步定位与建图（如双目 ORB-SLAM2，评测时关闭回环检测以公平比对里程计） |
| ATE | Absolute Trajectory Error | 绝对轨迹误差，由 `evaluate_euroc.py` 计算对齐后位姿平移 RMSE |
| MSCKF | Multi-State Constraint Kalman Filter | 多状态约束卡尔曼滤波，代表滤波派 VIO 方法（含 S-MSCKF 与作者自研版） |

## 为什么重要

在视觉与视觉-惯导里程计选型时，不同开源实现输出的轨迹时间格式、四元数顺序（`qw` 在前或在后）、坐标系原点以及是否启用回环检测各不相同，直接对比极易引入偏差。`symao/vio_evaluation` 提供了一套轻量的自动化批跑与评测脚手架（同时在仓内留存了 11 个 EuRoC 序列的实测对比结果表与轨迹图），清楚展示了如何在关闭回环的统一条件与 Horn 刚体对齐下测量各算法的 ATE RMSE 与单帧耗时。

## 核心机制与资料入口

- **分算法批处理运行器（`*/run_euroc.py` & `*/build.md`）**：按运行方式分为两类：
  - **ROS Bag 管线（`vins/run_euroc.py`、`smsckf/run_euroc.py`）**：通过 `subprocess.Popen` 拉起 `roslaunch`（如 `vins_estimator euroc.launch` 或 `msckf_vio msckf_vio_euroc.launch`），随后以 `rosbag play` 回放 `.bag` 并重命名输出为 `out_<seq>.txt`；`README.md` 也特别指出基于 ROS Bag 回放时若处理帧率低于图像发布频率可能丢帧，因此与直接读取 `.zip`（ASL 格式）的算法存在一定公平性差异。
  - **无 ROS 离线管线（`orbslam/run_euroc.py`、`svo2/run_euroc.py`、`msckf/run_euroc.py`）**：直接读取 EuRoC ASL 解压目录（`mav0/cam0/data`、`cam1/data`）与 `euroc_stamp/*.txt` 时间戳文件，调用各自编译好的可执行文件（如 `stereo_euroc`、`demo_stereo_euroc`、`demo_euroc`）并收集结果。
- **单算法评测（`evaluate_euroc.py`）**：遍历结果目录中的 `out_*.txt`，先用 `format_own` 调整四元数分量顺序为 `tx ty tz qx qy qz qw` 写入 `est_*.txt`，再由 `associate.associate`（源自 TUM `associate.py`，BSD 许可）按最大时间差 `0.02s` 匹配真值时间戳，调用 `align.align`（Horn SVD 闭式 $SE(3)$ 对齐，默认 `scale=1.0`）统计 `rmse`、`mean`、`median`、`std`、`min`、`max` 及跳过前 10% 帧后的单帧耗时 `tmean`/`tmin`/`tmax`，导出 `result.csv` 与轨迹图 `traj_*.png`。
- **跨算法横向比较（`compare_evaluate.py` & `collect_pngs.py`）**：`compare_rmse` 汇总各算法 `result.csv` 拼接输出 `ate.csv`，`compare_traj` 将多算法对齐后的轨迹与真值同图绘制并导出。

### 评测流程

```mermaid
flowchart LR
  DATA["EuRoC 数据集<br/>(ASL .zip 或 .bag)"] --> RUN["分算法批跑脚本<br/>(vins / smsckf / orbslam / svo2 / msckf)"]
  RUN --> RAW["输出轨迹与耗时<br/>(out_*.txt)"]
  RAW --> EVAL["evaluate_euroc.py<br/>format_own + associate + Horn align"]
  EVAL --> RES["生成单算法 result.csv & traj_*.png"]
  RES --> CMP["compare_evaluate.py<br/>汇总 ate.csv 与多算法轨迹对比图"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant User as "评测人员 CLI"
  participant Runner as "vins/run_euroc.py 或 orbslam/run_euroc.py"
  participant Eval as "evaluate_euroc.py"
  participant Assoc as "associate.py"
  participant Align as "align.py (Horn SVD)"
  participant Cmp as "compare_evaluate.py"
  User->>Runner: "配置本地路径后运行 run_euroc.py"
  Runner-->>User: "输出各序列轨迹 out_*.txt"
  User->>Eval: "python evaluate_euroc.py <vio_result_dir>"
  loop "遍历 out_*.txt 与 groundtruth/*.txt"
    Eval->>Eval: "format_own() 规范列序为 est_*.txt"
    Eval->>Assoc: "associate(gt, est, offset=0, max_difference=0.02)"
    Assoc-->>Eval: "返回匹配时间戳对"
    Eval->>Align: "align(second_xyz, first_xyz) 求解 R, t 与平移误差"
    Align-->>Eval: "返回 rot, trans, trans_error"
  end
  Eval-->>User: "写出 result.csv 与 traj_*.png"
  User->>Cmp: "python compare_evaluate.py alg1,alg2 dir1 dir2"
  Cmp-->>User: "汇总 ate.csv 并绘制多算法对比图"
```

*图依据：基于 `README.md`、`evaluate_euroc.py`、`compare_evaluate.py`、`align.py`、`associate.py` 及各算法 `run_euroc.py` 源码整理。*

## 工程实践

- **路径与 Python 版本适配**：各 `run_euroc.py` 与 `evaluate_euroc.py` 均在 `__main__` 中硬编码了原作者本机路径（如 `/home/symao/...`），使用前须修改对应路径；此外代码中存在 Python 2 惯用写法（如 `dict.keys().sort()`、`np.matrix` 及依赖 `evo` 之前的旧版 TUM `associate.py`），在 Python 3 环境下运行需先对 `keys()` 包装 `list(...)`。
- **对比公平性边界**：`README.md` 表格明确注明 VINS-Mono 与 ORB-SLAM2 评测时均手动关闭了回环检测（Unable loop closure），且单帧耗时 `Average cost` 口径随算法内部统计位置略有差异（如 VINS 仅计 `processImage()` 后端，不含前端光流和预积分）。

## 局限

- 本页是对提交 `7befee92` 的静态源码与文档核对，未搭建 ROS/VINS/ORB-SLAM2/SVO2 编译环境重新运行 EuRoC 数据集，也未独立复核仓库表中所列基准数值。
- 仓库仅提供封装调度与评估脚本，不包含被测 SLAM/VIO 算法源码，且根目录未提供 `LICENSE` 文件（仅 `associate.py` 文件头带有 TUM BSD 声明）。

## 关联页面

- [robot-state-estimation-workflow](../methods/robot-state-estimation-workflow.md)
- [lidar-odometry-fusion](../methods/lidar-odometry-fusion.md)

## 参考来源

- [上游 GitHub](https://github.com/symao/vio_evaluation)
- [核对的 README](https://github.com/symao/vio_evaluation/blob/7befee925b3394f10825309a5ada96ca2fa89c47/README.md)
- [单算法评测脚本 evaluate_euroc.py](https://github.com/symao/vio_evaluation/blob/7befee925b3394f10825309a5ada96ca2fa89c47/evaluate_euroc.py)
- [多算法对比脚本 compare_evaluate.py](https://github.com/symao/vio_evaluation/blob/7befee925b3394f10825309a5ada96ca2fa89c47/compare_evaluate.py)
- [刚体对齐模块 align.py](https://github.com/symao/vio_evaluation/blob/7befee925b3394f10825309a5ada96ca2fa89c47/align.py)
- [档案与版本信息](../../sources/repos/repo-symao-vio-evaluation.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
