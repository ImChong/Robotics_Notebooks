---
type: entity
project_id: learned-safe-sets
tags:
  - paper
  - motion-planning
  - control
status: complete
updated: 2026-12-10
arxiv: "2611.06196"
code: https://github.com/idra-lab/safe-mpc
related:
  - ../tasks/locomotion.md
  - ../tasks/manipulation.md
  - ../overview/embodied-station-2026-11-06-20-papers-technology-map.md
sources:
  - ../../sources/papers/learned_safe_sets_arxiv_2611_06196.md
  - ../../sources/repos/learned_safe_sets.md
  - ../../sources/blogs/wechat_embodied_station_20_papers_curobov2_fast_halo_humanwam_2026-11-06.md
summary: "Learned Safe Sets（arXiv:2611.06196）：规划器在预测轨迹的中间节点检查能否回到安全集合，求解遇阻时可切换到备用动作。"
original: ../../sources/papers/learned_safe_sets_arxiv_2611_06196.md
---

# Learned Safe Sets（arXiv:2611.06196）

**Learned Safe Sets**（*Beyond Terminal Constraints: Reliable Robot Control with Learned Safe Sets*，[arXiv:2611.06196](https://arxiv.org/abs/2611.06196)，[代码](https://github.com/idra-lab/safe-mpc)）来自 [具身智能小站 2026-11-06 盘点](../../sources/blogs/wechat_embodied_station_20_papers_curobov2_fast_halo_humanwam_2026-11-06.md)，属「运动与控制」组。

## 一句话定义

**规划器在预测轨迹的中间节点检查能否回到安全集合，求解遇阻时可切换到备用动作。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Learned Safe Sets | Beyond Terminal Constraints: Reliable Robot Control with Learned Safe Sets | 本文方法 / 基准的简称 |

## 为什么重要

- 让机械臂提前给自己留一条安全退路。作者也在六轴 Z1 上测试了参考轨迹跟踪，安全结论依赖论文对集合的假设。
- 开源结论：**已开源**（步骤 2.5，2026-11-06）。仓库可达（git ls-remote）。
- 同期同组工作见 [按路段调速的规划、虚拟房间到真机的人形动作与人类视频缩放：具身智能小站 11-06 期 20 篇阅读坐标](../overview/embodied-station-2026-11-06-20-papers-technology-map.md)。

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2611.06196](https://arxiv.org/abs/2611.06196) |
| **开源** | **已开源** |
| **要点** | 规划器在预测轨迹的中间节点检查能否回到安全集合，求解遇阻时可切换到备用动作。 |
| **文内指标** | 公众号转述：作者也在六轴 Z1 上测试了参考轨迹跟踪，安全结论依赖论文对集合的假设。 |

## 源码运行时序图

以下为按仓库入口（`idra-lab/safe-mpc`）推断的通用运行链路；入库日仅核实仓库可达，未逐文件阅读，具体脚本名以 README 为准。

```mermaid
sequenceDiagram
  participant U as 用户
  participant R as idra-lab/safe-mpc
  participant E as 环境 / 数据
  participant M as 模型 / 策略
  U->>R: clone + 安装依赖（README）
  U->>E: 准备基准 / 数据集或真机接口
  U->>R: 训练或加载预训练权重
  R->>M: 构建 Learned Safe Sets 模型
  U->>R: 运行评测脚本
  R->>E: 重置环境、取观测
  E-->>M: 观测
  M-->>E: 动作 / 预测
  R-->>U: 指标与日志
```

## 实验与评测

- 公众号转述：作者也在六轴 Z1 上测试了参考轨迹跟踪，安全结论依赖论文对集合的假设。
- **读法：** 本页为索引级摘要，依据公众号转述的官方摘要与仓库信息整理；逐项数字与 baseline 以原文 PDF 为准。

## 与其他工作对比

- 横向索引见 [按路段调速的规划、虚拟房间到真机的人形动作与人类视频缩放：具身智能小站 11-06 期 20 篇阅读坐标](../overview/embodied-station-2026-11-06-20-papers-technology-map.md)；同 arXiv 不重复造页。

## 结论

**让机械臂提前给自己留一条安全退路：作者也在六轴 Z1 上测试了参考轨迹跟踪，安全结论依赖论文对集合的假设。**

1. 开源边界：**已开源** — 仓库可达（git ls-remote）。
2. 核心机制：规划器在预测轨迹的中间节点检查能否回到安全集合，求解遇阻时可切换到备用动作。
3. 复现与选型前核对任务协议、硬件与基准口径，勿直接横比公众号摘录数字。

## 工程实践

- **集成与依赖：** 使用或复现时优先对照官方仓库 README / `sources/` 归档中的版本与硬件/仿真前提。
- **适用边界：** 超出原文试验工况或传感器模态时需补充标定与安全保护机制。

## 局限与风险

- 相关定量指标与泛化边界均取决于原始论文、官方文档或公开数据集设定。
- 开源状态、许可协议或实验覆盖范围未标明处需在工程接入前进一步核验。

## 关联页面

- [locomotion](../tasks/locomotion.md)
- [manipulation](../tasks/manipulation.md)
- [embodied-station-2026-11-06-20-papers-technology-map](../overview/embodied-station-2026-11-06-20-papers-technology-map.md)

## 参考来源

- [learned_safe_sets_arxiv_2611_06196.md](../../sources/papers/learned_safe_sets_arxiv_2611_06196.md)
- [wechat_embodied_station_20_papers_curobov2_fast_halo_humanwam_2026-11-06.md](../../sources/blogs/wechat_embodied_station_20_papers_curobov2_fast_halo_humanwam_2026-11-06.md)
- [arXiv:2611.06196](https://arxiv.org/abs/2611.06196)

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2611.06196)
- [https://github.com/idra-lab/safe-mpc](https://github.com/idra-lab/safe-mpc)
