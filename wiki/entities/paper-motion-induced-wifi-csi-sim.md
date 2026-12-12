---
type: entity
project_id: motion-induced-wifi-csi-sim
tags:
  - paper
  - navigation
  - mobile-robot
status: complete
updated: 2026-12-12
arxiv: "2610.34034"
code: https://github.com/baharhaghighat/DARS_2026_Dijkstra_et_al
related:
  - ../tasks/locomotion.md
  - ../concepts/sim2real.md
  - ../methods/reinforcement-learning.md
  - ../overview/embodied-station-2026-10-28-59-papers-technology-map.md
sources:
  - ../../sources/papers/health-next500-416-motion-induced-wifi-csi-sim.md
  - ../../sources/papers/motion_induced_wifi_csi_sim_arxiv_2610_34034.md
  - ../../sources/repos/motion_induced_wifi_csi_sim.md
  - ../../sources/blogs/wechat_embodied_station_59_papers_human_video_to_robot_experience_2026-10-28.md
summary: "Motion-Induced WiFi-CSI Sim（arXiv:2610.34034）：把 WiFi 信道状态与机器人运动结合，在 Gazebo 中生成信号，支持虚拟天线阵列方位估计。"
original: ../../sources/papers/health-next500-416-motion-induced-wifi-csi-sim.md
---

# Motion-Induced WiFi-CSI Sim（arXiv:2610.34034）

**Motion-Induced WiFi-CSI Sim**（*Enabling Motion-Induced WiFi-CSI Sensing in Multi-Robot Systems: A Simulation Framework*，[arXiv:2610.34034](https://arxiv.org/abs/2610.34034)，[代码](https://github.com/baharhaghighat/DARS_2026_Dijkstra_et_al)）来自 [具身智能小站 2026-10-28 盘点](../../sources/blogs/wechat_embodied_station_59_papers_human_video_to_robot_experience_2026-10-28.md)，属「导航、无人机与群体」组。

## 一句话定义

**把 WiFi 信道状态与机器人运动结合，在 Gazebo 中生成信号，支持虚拟天线阵列方位估计。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Motion-Induced WiFi-CSI Sim | Enabling Motion-Induced WiFi-CSI Sensing in Multi-Robot Systems: A Simulation Framework | 本文方法 / 基准的简称 |
| CSI | Channel State Information | WiFi 信道状态信息 |

## 为什么重要

- 在仿真中复现运动诱发无线感知。以 TurtleBot3 仿真和实测对照，降低无线定位实验门槛。
- 开源结论：**已开源**（步骤 2.5，2026-10-28）。仓库可达（git ls-remote）。
- 同期同组工作见 [潜在动作、免渲染事件仿真与机器人评测：具身智能小站 10-28 期 59 篇阅读坐标](../overview/embodied-station-2026-10-28-59-papers-technology-map.md)。

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2610.34034](https://arxiv.org/abs/2610.34034) |
| **开源** | **已开源** |
| **要点** | 把 WiFi 信道状态与机器人运动结合，在 Gazebo 中生成信号，支持虚拟天线阵列方位估计。 |
| **文内指标** | 公众号转述：以 TurtleBot3 仿真和实测对照，降低无线定位实验门槛。 |

## 源码运行时序图

以下为按仓库入口（`baharhaghighat/DARS_2026_Dijkstra_et_al`）推断的通用运行链路；入库日仅核实仓库可达，未逐文件阅读，具体脚本名以 README 为准。

```mermaid
sequenceDiagram
  participant U as 用户
  participant R as baharhaghighat/DARS_2026_Dijkstra_et_al
  participant E as 环境 / 数据
  participant M as 模型 / 策略
  U->>R: clone + 安装依赖（README）
  U->>E: 准备基准 / 数据集或真机接口
  U->>R: 训练或加载预训练权重
  R->>M: 构建 Motion-Induced WiFi-CSI Sim 模型
  U->>R: 运行评测脚本
  R->>E: 重置环境、取观测
  E-->>M: 观测
  M-->>E: 动作 / 预测
  R-->>U: 指标与日志
```

## 实验与评测

- 公众号转述：以 TurtleBot3 仿真和实测对照，降低无线定位实验门槛。
- **读法：** 本页为索引级摘要，依据公众号转述的官方摘要与仓库信息整理；逐项数字与 baseline 以原文 PDF 为准。

## 与其他工作对比

- 横向索引见 [潜在动作、免渲染事件仿真与机器人评测：具身智能小站 10-28 期 59 篇阅读坐标](../overview/embodied-station-2026-10-28-59-papers-technology-map.md)；同 arXiv 不重复造页。

## 结论

**在仿真中复现运动诱发无线感知：以 TurtleBot3 仿真和实测对照，降低无线定位实验门槛。**

1. 开源边界：**已开源** — 仓库可达（git ls-remote）。
2. 核心机制：把 WiFi 信道状态与机器人运动结合，在 Gazebo 中生成信号，支持虚拟天线阵列方位估计。
3. 复现与选型前核对任务协议、硬件与基准口径，勿直接横比公众号摘录数字。

## 工程实践

只在授权的实验机器人之间比较方位估计，按轨迹类型以及仿真、实物分层统计。

## 局限与风险

模拟噪声及限定实验条件下的方位结果不是泛场景覆盖，不用于推断未参与者的行为。

## 一手资料复核

图 3 对照 TurtleBot3 Waffle 实体与仿真，图 5 单列二维圆轨迹、图 6 报随机轨迹随信号噪声的方位误差。

模拟噪声及限定实验条件下的方位结果不是泛场景覆盖，不用于推断未参与者的行为。

## 关联页面

- [locomotion](../tasks/locomotion.md)
- [sim2real](../concepts/sim2real.md)
- [reinforcement-learning](../methods/reinforcement-learning.md)
- [embodied-station-2026-10-28-59-papers-technology-map](../overview/embodied-station-2026-10-28-59-papers-technology-map.md)

## 参考来源

- [一手资料与原文核对](../../sources/papers/health-next500-416-motion-induced-wifi-csi-sim.md)

- [motion_induced_wifi_csi_sim_arxiv_2610_34034.md](../../sources/papers/motion_induced_wifi_csi_sim_arxiv_2610_34034.md)
- [wechat_embodied_station_59_papers_human_video_to_robot_experience_2026-10-28.md](../../sources/blogs/wechat_embodied_station_59_papers_human_video_to_robot_experience_2026-10-28.md)
- [arXiv:2610.34034](https://arxiv.org/abs/2610.34034)

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2610.34034)
- [https://github.com/baharhaghighat/DARS_2026_Dijkstra_et_al](https://github.com/baharhaghighat/DARS_2026_Dijkstra_et_al)
