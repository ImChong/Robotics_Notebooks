---
type: entity
project_id: vi-rgb-d-slam-with-encoders
tags:
  - paper
  - planning
  - optimization
status: complete
updated: 2026-12-12
arxiv: "2610.41768"
code: https://github.com/leavesnight/ORB_SLAM2
related:
  - ../methods/lidar-odometry-fusion.md
  - ../tasks/locomotion.md
  - ../concepts/sim2real.md
  - ../overview/embodied-station-2026-11-03-49-papers-technology-map.md
original: ../../sources/papers/vi_rgb_d_slam_with_encoders_arxiv_2610_41768.md
sources:
  - ../../sources/papers/vi_rgb_d_slam_with_encoders_arxiv_2610_41768.md
  - ../../sources/repos/vi_rgb_d_slam_with_encoders.md
  - ../../sources/blogs/wechat_embodied_station_49_papers_sacq_action_aware_quantization_2026-11-03.md
summary: "VI RGB-D SLAM with Encoders（arXiv:2610.41768）：紧耦合视觉、惯性、编码器与深度观测，改善差速轮式机器人的定位鲁棒性。"
---

# VI RGB-D SLAM with Encoders（arXiv:2610.41768）

**VI RGB-D SLAM with Encoders**（*Visual-Inertial RGB-D SLAM with Encoders for a Differential Wheeled Robot*，[arXiv:2610.41768](https://arxiv.org/abs/2610.41768)，[代码](https://github.com/leavesnight/ORB_SLAM2)）来自 [具身智能小站 2026-11-03 盘点](../../sources/blogs/wechat_embodied_station_49_papers_sacq_action_aware_quantization_2026-11-03.md)，属「规划、优化与感知基础」组。

## 一句话定义

**紧耦合视觉、惯性、编码器与深度观测，改善差速轮式机器人的定位鲁棒性。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VI RGB-D SLAM with Encoders | Visual-Inertial RGB-D SLAM with Encoders for a Differential Wheeled Robot | 本文方法 / 基准的简称 |

## 为什么重要

- 用编码器补足视觉短时失效。正文注明其已发表于 2022 年，本期作为新增索引中的历史工作补充阅读。
- 开源结论：**部分开源**（步骤 2.5，2026-11-03）。论文明确链接 leavesnight/ORB_SLAM2；链接能确认作者参考入口，未据此声称复现全部数据或和新版本完全一致。
- 同期同组工作见 [动作感知量化、失败定位与可验证自主：具身智能小站 11-03 期 49 篇阅读坐标](../overview/embodied-station-2026-11-03-49-papers-technology-map.md)。

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2610.41768](https://arxiv.org/abs/2610.41768) |
| **开源** | **部分开源** |
| **要点** | 紧耦合视觉、惯性、编码器与深度观测，改善差速轮式机器人的定位鲁棒性。 |
| **文内指标** | 公众号转述：正文注明其已发表于 2022 年，本期作为新增索引中的历史工作补充阅读。 |

## 源码运行时序图

以下为按仓库入口（`leavesnight/ORB_SLAM2`）推断的通用运行链路；入库日仅核实仓库可达，未逐文件阅读，具体脚本名以 README 为准。

```mermaid
sequenceDiagram
  participant U as 用户
  participant R as leavesnight/ORB_SLAM2
  participant E as 环境 / 数据
  participant M as 模型 / 策略
  U->>R: clone + 安装依赖（README）
  U->>E: 准备基准 / 数据集或真机接口
  U->>R: 训练或加载预训练权重
  R->>M: 构建 VI RGB-D SLAM with Encoders 模型
  U->>R: 运行评测脚本
  R->>E: 重置环境、取观测
  E-->>M: 观测
  M-->>E: 动作 / 预测
  R-->>U: 指标与日志
```

## 实验与评测

- 公众号转述：正文注明其已发表于 2022 年，本期作为新增索引中的历史工作补充阅读。
- **读法：** 本页为索引级摘要，依据公众号转述的官方摘要与仓库信息整理；逐项数字与 baseline 以原文 PDF 为准。

## 与其他工作对比

- 横向索引见 [动作感知量化、失败定位与可验证自主：具身智能小站 11-03 期 49 篇阅读坐标](../overview/embodied-station-2026-11-03-49-papers-technology-map.md)；同 arXiv 不重复造页。

## 结论

**用编码器补足视觉短时失效：正文注明其已发表于 2022 年，本期作为新增索引中的历史工作补充阅读。**

1. 开源边界：**部分开源** — 论文明确链接 leavesnight/ORB_SLAM2；链接能确认作者参考入口，未据此声称复现全部数据或和新版本完全一致。
2. 核心机制：紧耦合视觉、惯性、编码器与深度观测，改善差速轮式机器人的定位鲁棒性。
3. 复现与选型前核对任务协议、硬件与基准口径，勿直接横比公众号摘录数字。

## 工程实践

把编码器预积分约束连到低纹理缺帧前后的状态；真机比较先校验时间戳缓存、时间偏移和编码器量程，优先对比估计覆盖率及同步协议。

## 局限与风险

实验集中在自采差速平台；EuRoC 不含轮编码器，不能用其对比来验证补轮编码器的收益。出现打滑时轮运动观测可能偏离真实底盘位移。

### 原文证据核对

表 III 高速编码器缓存的室内实验，VIEOS2 位置 RMSE 0.024 m、估计比例 100%；视觉 ORB-SLAM2 是 0.024 m、71%，因此改进主要是轨迹覆盖，不能把同 RMSE 宣传成更高精度。

## 关联页面

- [manipulation](../methods/lidar-odometry-fusion.md)
- [locomotion](../tasks/locomotion.md)
- [sim2real](../concepts/sim2real.md)
- [embodied-station-2026-11-03-49-papers-technology-map](../overview/embodied-station-2026-11-03-49-papers-technology-map.md)

## 参考来源

- [vi_rgb_d_slam_with_encoders_arxiv_2610_41768.md](../../sources/papers/vi_rgb_d_slam_with_encoders_arxiv_2610_41768.md)
- [wechat_embodied_station_49_papers_sacq_action_aware_quantization_2026-11-03.md](../../sources/blogs/wechat_embodied_station_49_papers_sacq_action_aware_quantization_2026-11-03.md)
- [arXiv:2610.41768](https://arxiv.org/abs/2610.41768)

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2610.41768)
- [https://github.com/leavesnight/ORB_SLAM2](https://github.com/leavesnight/ORB_SLAM2)
