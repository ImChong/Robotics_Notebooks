---
type: entity
project_id: brainco-comar-revohuman-dataset
project: https://huggingface.co/datasets/BrainCoTech/BrainCo-CoMaR-RevoHuman
status: complete
updated: 2026-12-25
tags: [dataset, tactile-sensing, dexterous-manipulation, human-demonstration, bimanual, mcap, egocentric]
summary: "强脑科技第一视角人类双手示范，42关节角、每手241个力触点与头腕摄像头按实际时间戳记录；固定快照15,675个episode、125任务、102.38小时，CC BY 4.0。"
original:
  - ../../sources/datasets/brainco-comar-revohuman.md
sources:
  - ../../sources/datasets/brainco-comar-revohuman.md
related:
  - ./dataset-brainco-teleop-revotron.md
  - ../methods/robot-learning-data-pipelines.md
  - ../tasks/bimanual-manipulation.md
  - ./paper-touch-aoe.md
  - ./paper-ego2dex.md
---

# BrainCo CoMaR RevoHuman：人类双手运动与触觉示范数据集

## 一句话定义

用真人佩戴的 PTV1 全指触觉手套、三路 Vive tracker 和头腕相机记录双手日常操作，并用时间戳、手模型和分层任务标注将观测组织成可定位的 MCAP episode。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| CoMaR | Contact Map Representation | 接触地图表征 |
| PTV1 | PTV1 tactile glove（产品型号） | 双手全指触觉与角度测量 |
| MCAP | MCAP container format | 嵌入消息定义的时间序列容器 |
| CDR | Common Data Representation | ROS 2 消息序列化 |
| URDF | Unified Robot Description Format | 关节、链接和几何描述 |
| IMU | Inertial Measurement Unit | 惯性测量 |
| FK | Forward Kinematics | 从关节状态计算各链接位姿 |

## 为什么重要

人体第一视角数据不限于视频与手姿估计：触觉手套提供实际测量的逐点力标量，有望为接触过程分段、接触先验与跨本体数据对齐提供监督。它不直接提供机器人关节命令，也不意味着无机器人数据即可得到闭环策略。

## 核心信息与实际公开范围

| 字段 | 内容 |
|---|---|
| 机构 | 强脑科技（BrainCo） |
| 数据卡、格式与许可 | [固定 README](https://huggingface.co/datasets/BrainCoTech/BrainCo-CoMaR-RevoHuman/blob/a7cfe4e2ec73988cba0d1c50654521b5771dbf10/README.md) · [FORMAT](https://huggingface.co/datasets/BrainCoTech/BrainCo-CoMaR-RevoHuman/blob/a7cfe4e2ec73988cba0d1c50654521b5771dbf10/FORMAT.md) · CC BY 4.0 |
| 发布快照 | a7cfe4e2，2026-12-25 10:29 UTC；公开、非 gated |
| 实际索引 | 125 tasks、15,675 MCAP/JSON episode，时长字段合计 102.38 h，MCAP 2.614 TB |
| HF 数据 viewer | default/train：125 条任务预览（2 列）；episodes/train：15,675 条索引记录（14 列） |
| 原始发布说明 | 任务表仍称 119 tasks、上传约 100 h；不得用旧说明覆盖当前文件索引 |

## 核心原理与流程总览

```mermaid
flowchart LR
  G["双手 PTV1 角度与逐触点力"] --> M["每 episode 一份 ROS 2 CDR MCAP"]
  T["双手和头部 Vive 位姿及 IMU"] --> M
  C["头部双鱼眼与双腕相机"] --> M
  H["手模型 URDF 和触觉布局"] --> M
  M --> J["同名 JSON 语义标注"]
  V["每任务 vocab 和成功判据"] --> J
  J --> P["episodes.parquet 索引"]
  M --> P
  P --> L["按 episode 与时间戳读取"]
```

| 流 | 标称频率 | 数值及单位 |
|---|---:|---|
| 双手关节 /revohuman/pair/joint_states | 200 Hz | name[42]、position[42] rad，0–20 左手、21–41 右手，NaN 表示无效；速度/effort 为空 |
| tactile_left、tactile_right | 约 215 Hz | 每 hand 241 个 float32 触点力值，N |
| 三 tracker /pose_world、双掌 /pose_world、/pose_cam | 125 Hz（相机系最多 125 Hz） | 平移 m、四元数 xyzw |
| 三 tracker IMU | 250 Hz | 线加速度 m/s²、角速度 rad/s，无姿态估计 |
| EGO 头部双鱼眼 | 30 Hz | 1920×1200/眼 H.264，图像及 CameraInfo |
| 双腕相机 | 30 Hz | 640×480 JPEG，rgb1 左、rgb2 右 |

每手角度按食指、中指、无名指、小指、拇指排列；各指先末节再向根部。触点编号 0–56 拇指、57–105 食指、106–154 中指、155–203 无名指、204–240 小指；tactile-flat.json 给零关节位姿掌坐标下的 mm 坐标，不是世界坐标。手模型 41f875bf（42 continuous joints）的左右掌分别由各自 /eef/pose_world 布置，不能用 URDF 为连树设置的 left_right_joint 固定偏移替代实时双手位姿。

格式 v6、21 topics、8 嵌入 schema、48 个手模型附件；episode 时轴从 0 开始，log_time、publish_time、Header.stamp 相同。关节与触觉不同频率、相机也独立采样，必须按时间戳最近邻或插值；腕相机 30.3 ms rolling shutter，实际曝光中心最多约晚 15 ms。world 每回合局部固定且近似竖直，跨 episode 不共享绝对基准；相机系掌姿适用于统一视觉参考。

任务级提供 instruction 与 success 文本判据；subtask segments 连续覆盖时间区间，用 vocab 内 ID、52 种技能动词和 active hand 标注，非任务段 other；长装拆任务标注因 240 帧采样更粗。索引实测 needs_review=true 3,490 条（22.26%），为需复查的自动标记而非失败率。

## 工程实践

固定索引可直接用 PyArrow / pandas 读取，按 task 取小样，而非下载全库。先按 episode 冻结文件列表、内容哈希与许可，解析 MCAP embedded schema，再用时间戳对齐、NaN mask 与触觉点在手模型的映射。官方数据卡给具体 reader 示例；没有专用策略训练或真机部署脚本。

```python
import pandas as pd
eps = pd.read_parquet("revohuman/episodes.parquet")
print(eps.groupby("task")["duration_s"].median())
```

## 源码运行时序图

```mermaid
sequenceDiagram
  participant U as README reader 示例
  participant J as Episode JSON
  participant R as mcap.make_reader
  participant D as DecoderFactory
  U->>J: 读取 instruction 和 segments
  U->>R: 打开同名 MCAP
  R-->>U: iter_metadata 及手模型 iter_attachments
  U->>R: iter_decoded_messages 选关节和左手触觉
  R->>D: CDR 消息按嵌入 schema 解码
  D-->>U: position 42D 或 tactile data 241D 与时间戳
```

上图严格对应数据卡 Python 读取示例。实际核对：press_cap_onto_pen/episode_000000 文件索引与 JSON 一致，12.099 s、364 帧、6 段；HTTP Range 验证 79,327,992 B、首尾 MCAP magic、ros2 profile。进一步读取 51.1 KB summary：8 schemas、21 channels、48 attachments、33,966 条消息，左/右触觉 2,607/2,600、关节 2,418，头部视频各 364 帧。未下载整份 MCAP、未重新计算全文 SHA256 或验证训练。

## 局限与风险

- 逐点力标量测量不等于三轴剪切力，也不是像素级触觉地图真值；尺度和点位对应须用各手模型核算。
- 按相机索引拼表会产生时差，跨 episode world 不可直接混合。
- CC BY 4.0 覆盖本集数据及附带手/头模型，另一个 RevoTron 数据集是 CC BY-NC 4.0，不可混淆。
- 公开 train 仅是 HF 配置名，既没有独立泛化测试划分，也没有闭环政策成功率。上传持续变化，固定 revision 是复现前提。

## 关联页面

- [BrainCo Teleop RevoTron](./dataset-brainco-teleop-revotron.md)：真机双臂与手关节状态/命令配对的独立数据集。
- [机器人学习数据管线](../methods/robot-learning-data-pipelines.md)：对齐、冻结、质量检查。
- [双臂操作](../tasks/bimanual-manipulation.md)：双手协作技能与独立闭环验证。
- [Touch-AoE](./paper-touch-aoe.md)：区分触觉实测、视觉估计与相对响应。
- [Ego2Dex](./paper-ego2dex.md)：跨具身动作空间仍需适配。
- [具身数据纵深路线](../../roadmap/depth-embodied-data.md)

## 参考来源

- [官方数据卡、格式和索引实测归档](../../sources/datasets/brainco-comar-revohuman.md)

## 推荐继续阅读

- [官方技术报告](https://braincotech.github.io/brainco-revohuman-sdk/techreport/#report)
- [官方 MCAP 读取示例](https://huggingface.co/datasets/BrainCoTech/BrainCo-CoMaR-RevoHuman#loading)
