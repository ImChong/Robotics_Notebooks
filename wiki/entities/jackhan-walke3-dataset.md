---
type: entity
title: WalkE3-Dataset（E3 运动 CSV 与 MuJoCo 回放）
tags: [dataset, humanoid, mujoco, csv, motion, jackhan-sdu, walke3]
summary: "以 CSV 记录根位姿、四元数与 21 关节角；脚本将序列转为含体坐标系线角速度与关节速度的 JSON 运动文件，并在 MuJoCo 中按帧回放，附带 Matplotlib 速度曲线。"
updated: 2026-12-10
status: complete
related:
  - ./jackhan-walke3-e3-ecosystem.md
  - ./jackhan-mujoco-walke3-simulation.md
  - ../concepts/motion-retargeting.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/repos/jackhan-walke3-dataset.md
original: ../../sources/repos/jackhan-walke3-dataset.md
---

# WalkE3-Dataset（E3 运动 CSV 与 MuJoCo 回放）

## 一句话定义

WalkE3-Dataset 是针对 E3 人形机器人的运动数据转换与仿真回放工具集：将 28 列 CSV 动作帧（根位置 + 四元数 + 21 关节角）转换为含体坐标系线速度/角速度的 JSON 格式，并在 MuJoCo 中逐帧运动学回放。

本仓库提供 E3 人形运动的 CSV 列定义、体坐标速度估计与 JSON 运动导出，并可在 MuJoCo 中回放轨迹。

**定位**：把 **28 列 CSV**（根位置、四元数 x-y-z-w、21 关节）处理为 **55 元/帧** 的 JSON 运动（追加体坐标系根线速度、根角速度、关节速度），并提供 `visualize_txt.py` 在 MuJoCo 中播放。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| MuJoCo | Multi-Joint dynamics with Contact | 接触丰富的刚体物理仿真引擎 |
| MoCap | Motion Capture | 动作捕捉，参考动作与演示数据的主要来源 |
| DoF | Degrees of Freedom | 自由度，人形通常 20–50+ 关节 |
| Retargeting | Motion Retargeting | 将人体/动物动作映射到目标机器人骨架 |

## 为什么重要与核心原理

- **数值微分**：中间帧用中心差分估计线速度；四元数差分换算角速度；边界帧用前向/后向差分（README「Technical Details」节）。
- **坐标变换**：将世界系速度左乘姿态逆，得到 README 所称 body frame 速度，便于与策略观测约定对齐。
- **帧率**：`original_fps` 与 `target_fps` 需满足整除关系以便下采样。

## 流程总览

```mermaid
flowchart LR
  csv["CSV 原始列<br/>28 维 / 帧"]
  c2t["csv2txt.py / csv2txt_back.py<br/>差分 + 坐标变换"]
  txt["JSON 运动 TXT<br/>55 维 / 帧 + 元数据"]
  vis["visualize_txt.py<br/>MuJoCo 回放"]

  csv --> c2t --> txt --> vis
```

## 源码运行时序图

依据 `JackHan-Sdu/WalkE3-Dataset` `csv2txt.py` 与 `visualize_txt.py`，展示 CSV 运动数据经体坐标系速度换算后写入 JSON 并在 MuJoCo 被动查看器回放的链路。

```mermaid
sequenceDiagram
  autonumber
  participant CSV as "28列 CSV 动作数据 (30 Hz)"
  participant Conv as "csv2txt.py (convert_csv_to_motion_txt)"
  participant TXT as "JSON 运动文件 (Frames)"
  participant Vis as "visualize_txt.py (mj_play_from_txt)"
  participant MJ as "MuJoCo (mujoco.viewer.launch_passive)"
  CSV->>Conv: 读取位置、四元数与 21 DoF 关节角
  Conv->>Conv: world_to_body() & quat_diff_to_angular_velocity() 计算体速度
  Conv-->>TXT: 按 target_fps 抽样写入 JSON Frames
  TXT->>Vis: 加载 Frames 与 robot_models/e3/scene.xml
  Vis->>MJ: 设置 timestep = 1/fr 并按帧写入状态与相机追踪 pelvis_link
```

## 工程实践

- **帧率与四元数约定：** `csv2txt.py` 要求 `original_fps % target_fps == 0`，且 CSV/SciPy 默认采用 `(x, y, z, w)` 四元数顺序，接入 MuJoCo `qpos`（通常为 `w, x, y, z`）前须检查模型配置文件与转换脚本映射一致。

## 常见误区或局限

- **2026-11-13 维护复核：** [官方 README（d456717）](https://github.com/JackHan-Sdu/WalkE3-Dataset/blob/d456717e5e0e34ecc33a731d608fdbd01b743d03/README.md) 仍给出 28 列 CSV、55 元/帧输出与正向/反向转换脚本；采样频率须整除，四元数为 x-y-z-w，许可仍是占位文本。本次未执行转换或验证运动可行性。
- **README 许可占位**：仓库正文写「Specify your license here」，二次分发前需确认作者最终选择的许可证。
- **数据不是「通用 MoCap」**：列定义绑定 E3 21-DoF 与特定根姿态约定，换机器人需重映射列语义。

## 与其他页面的关系

- **[生态总览](./jackhan-walke3-e3-ecosystem.md)**：说明本仓在整条工具链中的位置。
- **[Motion Retargeting](../concepts/motion-retargeting.md)**：若要把 CSV 运动迁移到其他骨架比例，需要额外的重定向层（本仓未内置）。
- [机器人学习数据管线 · Robot Learning Data Pipelines](../methods/robot-learning-data-pipelines.md)：将 28 列原始运动 CSV 通过数值差分与坐标变换处理为 55 维时间对齐的 JSON 运动数据。
- [Whole-Body Motion Tracking · 人形全身动作跟踪](../methods/whole-body-motion-tracking.md)：提供体坐标系速度与 21 关节角参考序列，用于人形全身运动跟踪与 MuJoCo 轨迹回放。

## 参考来源

- [WalkE3-Dataset 仓库归档](../../sources/repos/jackhan-walke3-dataset.md)

## 关联页面

- [JackHan-Sdu WalkE3 / HumanoidE3 工具链生态](./jackhan-walke3-e3-ecosystem.md)
- [Mujoco WalkerE3 手柄仿真](./jackhan-mujoco-walke3-simulation.md)
- [Motion Retargeting](../concepts/motion-retargeting.md)

## 推荐继续阅读

- 上游仓库 README：<https://github.com/JackHan-Sdu/WalkE3-Dataset>
