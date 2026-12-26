---
type: entity
project_id: brainco-teleop-revotron-dataset
project: https://huggingface.co/datasets/BrainCoTech/BrainCo-Teleop-RevoTron
status: complete
updated: 2026-12-25
tags: [dataset, bimanual, dexterous-manipulation, teleoperation, mcap, real-robot]
summary: "强脑科技 RevoTron 真实双臂灵巧手遥操作数据；实际文件树13,694个筛选episode、83任务，作者报告101小时；记录200Hz关节和60Hz命令、三视角图像，CC BY-NC 4.0。"
original:
  - ../../sources/datasets/brainco-teleop-revotron.md
sources:
  - ../../sources/datasets/brainco-teleop-revotron.md
related:
  - ./dataset-brainco-comar-revohuman.md
  - ../methods/robot-learning-data-pipelines.md
  - ../tasks/bimanual-manipulation.md
  - ./paper-raiden-bimanual-toolkit.md
---

# BrainCo Teleop RevoTron：真机双臂灵巧手遥操作数据集

## 一句话定义

人类遥操作固定底座 RevoTron 双 7-DoF 手臂（各配 Revo3 21 关节灵巧手），将机器人实测状态、遥操作目标和三视角视觉写入 ROS 2 MCAP。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| DoF | Degree of Freedom | 自由度 |
| MCAP | MCAP container format | 时间序列容器 |
| CDR | Common Data Representation | ROS 2 序列化 |
| MIT | MIT-style motor command interface | 含位置、速度、前馈力矩或 effort 与增益的命令接口 |
| VLM | Vision-Language Model | 作者用于分层抽检 |
| NC | NonCommercial | 非商业许可限制 |

## 为什么重要

与只记录真人动作的 RevoHuman 不同，本集记录实际机器人的关节和末端状态及命令，可构建同本体视觉-动作示范，尤其是双手传递物体、液体倾倒、工具使用和柔性物体操作。但遥操作过程中完成任务是示范证据，不是训练后策略的自主成功率。

## 核心信息与实际公开范围

| 字段 | 内容 |
|---|---|
| 机构 | 强脑科技（BrainCo） |
| 固定版本 | [5d283dad README](https://huggingface.co/datasets/BrainCoTech/BrainCo-Teleop-RevoTron/blob/5d283dad4ffad0a2862bbece34e2c6352874f99e/README.md)（2026-12-24 07:06 UTC） |
| 作者规模 | 83 任务，13,694 筛选轨迹、101.0 h，目标 4.25 TB |
| 树实测 | 13,694 个任务子目录 episodes/*.mcap，另 83 个代表 MCAP / 83 个预览；实际内容是否重复另核查 |
| HF viewer | default/train 83 行、2 列视频；samples.csv 83 行 8 列，非全量轨迹索引 |
| 许可与访问 | CC BY-NC 4.0；公开非 gated，不是无条件商用数据集 |
| 重定向就绪度 | RevoTron 的实测关节状态与目标命令可用于构建同本体示范。迁移到其他本体需校准坐标、映射动作与关节接口。 |

## 核心原理与流程总览

```mermaid
flowchart LR
  O["人类遥操作"] --> T["双臂末端目标与 MIT 关节命令"]
  T --> B["RevoTron 双臂与 Revo3 双手"]
  B --> S["实测关节和末端状态"]
  C["头相机与双腕 RGB"] --> M["每 episode 独立 MCAP"]
  T --> M
  S --> M
  M --> Q["MCAP 完整性和运动筛查"]
  Q --> V["分层 VLM 抽检"]
  V --> D["任务文件夹 curated episodes"]
  D --> P["代表样本 MCAP 与预览视频"]
```

| 流 | 标称频率 | 类型和内容 |
|---|---:|---|
| 双臂 joint_states、dynamic_joint_states | 200 Hz | 每臂 7 关节及接口数据 |
| 双臂 current_pose | 200 Hz | 测量末端位姿，base_link |
| 双臂 target_pose | 60 Hz | 遥操作目标末端位姿 |
| 双臂 joint_forward_mit_controller commands | 60 Hz（部分早期 200 Hz） | Arm MIT command |
| 双手 joint_states、dynamic_joint_states | 200 Hz | 每手 21 关节及接口数据 |
| 双手 joint_forward_mit_controller commands | 60 Hz（部分早期 200 Hz） | Hand MIT：position、velocity、effort、kp、kd |
| 头部、双腕 JPEG RGB | 30 Hz | 头 1280×720，双腕 640×480 |
| 主动头部 joint_states | 100 Hz | 只在有主动头的采集会话中出现 |

数据卡没有列出与 RevoHuman 241 触点力对应的机器人触觉流，不应臆测。部分记录流低于标称频率；468 条具有稳定头相机时钟偏差的 episode 只重对齐 CDR Header.stamp 为 log_time - 18 ms，保持 MCAP log_time 不变。跨相机同步用 Header.stamp，而不是一律使用 MCAP log_time。

代表任务表五类分别为抓放 30、收纳 19、工具及拧紧 13、液体 11、可变形物 10；3 台设备在 2026 年 9–12 月采集。作者的数据质量措施是自动完整性和运动检查与分层 VLM 抽检，并非逐条人工标注验收。

## 工程实践

先取 samples.csv（包含 task/category/robot/recorded/duration_s/size_bytes/mcap/preview）定位代表 MCAP，再按任务目录获取完整 episodes。文件树核对 83×2 个样本与预览路径无缺项，代表 CSV 合计 0.718h、30.59 GB，作者全量 101h 并非由此 CSV 可复算。训练数据划分建议按任务、机器和采集时间冻结，避免代表文件与原 episode 数据重复泄漏。不同早期命令频率应按实际消息计数和时间戳重采样，区分实测 state 与 target；MIT 回放需有机器人本体、安全限制及参数核对。

**源码运行时序图：不适用。** 数据卡仅给通用 Foxglove / mcap / rosbags 解析入口，未提供本集独立采集、训练或部署源码。本次只读检查 samples.csv 与 apple/apple.mcap HTTP Range：RevoTron 2、2026-09-30、18.6s、223,703,003 B，首尾 MCAP magic、ros2 profile 一致；约 82.3 KB summary 核对到头、双腕视频 558/553/542，左臂/左手关节各 3,710，双手命令 1,014/1,059，双臂目标各 1,116 条（18.5806 s 容器时间），未见触觉流。未下载整轨迹或闭环复现。

## 局限与风险

- 83 个视频 viewer 记录是代表任务预览，不是 83 次试验的成功率；13,694 个文件的存在也不是各自独立人工验收。
- CC BY-NC 4.0 限制商业使用，不可拿另一份 CC BY 4.0 人类数据集的许可替代。
- 本体为固定基座，换人形整身或其他灵巧手需校准、动作表征映射、关节名称及辅助模型，不能直接搬命令。
- 发布中无独立 test split、官方策略权重或闭环统一评测，不以采集规模推断泛化结果。

## 关联页面

- [BrainCo CoMaR RevoHuman](./dataset-brainco-comar-revohuman.md)：人体真实触觉与手姿的互补来源。
- [机器人学习数据管线](../methods/robot-learning-data-pipelines.md)：按时钟和动作接口处理。
- [双臂操作](../tasks/bimanual-manipulation.md)：协调技能与操作基准。
- [Raiden 2.0](./paper-raiden-bimanual-toolkit.md)：另一套真实双臂数据及数字孪生策略评估，区分示范和测试。
- [具身数据纵深路线](../../roadmap/depth-embodied-data.md)

## 参考来源

- [官方数据卡及公开文件实测归档](../../sources/datasets/brainco-teleop-revotron.md)

## 推荐继续阅读

- [官方技术报告](https://braincotech.github.io/brainco-revohuman-sdk/techreport/#report)
- [官方样本索引](https://huggingface.co/datasets/BrainCoTech/BrainCo-Teleop-RevoTron/resolve/5d283dad4ffad0a2862bbece34e2c6352874f99e/samples.csv)
