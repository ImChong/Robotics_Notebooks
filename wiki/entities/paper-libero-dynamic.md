---
type: entity
project_id: libero-dynamic
tags: [paper, benchmark, evaluation]
status: complete
updated: 2027-01-02
arxiv: "2610.24579"
project: "https://renshaojie233.github.io/LIBERO-Dynamic/"
code: "https://github.com/renshaojie233/LIBERO-Dynamic"
summary: "LIBERO-Dynamic（arXiv:2610.24579）：模型在静态桌面上成功，不代表能抓住移动中的目标。"
original: ../../sources/papers/libero_dynamic_arxiv_2610_24579.md
sources:
  - ../../sources/papers/libero_dynamic_arxiv_2610_24579.md
  - ../../sources/repos/libero_dynamic.md
  - ../../sources/sites/libero-dynamic.md
  - ../../sources/blogs/wechat_embodied_station_56_papers_libero_dynamic_latency_eval_2026-11-01.md
related:
  - ../concepts/simulation-evaluation-infrastructure.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
  - ../overview/embodied-station-2026-11-01-56-papers-technology-map.md
  - ../queries/embodied-eval-benchmark-selection-loop.md
authors:
  - "Shaojie Ren"
  - "Jingwen Sun"
  - "Zezhi Liu"
  - "Hongjin Chen"
  - "Xin Jin"
  - "Wei Zou"
  - "Zhibo Chen"
---

# LIBERO-Dynamic（arXiv:2610.24579）

**LIBERO-Dynamic**（*LIBERO-Dynamic: Benchmarking Robotic Manipulation in Dynamic Environments*，[arXiv:2610.24579](https://arxiv.org/abs/2610.24579)，[项目页](https://renshaojie233.github.io/LIBERO-Dynamic/)，[代码](https://github.com/renshaojie233/LIBERO-Dynamic)）来自 [具身智能小站 2026-11-01 盘点](../../sources/blogs/wechat_embodied_station_56_papers_libero_dynamic_latency_eval_2026-11-01.md)，属「评测与基准」组。

> 署名核对（2027-01-02）：[arXiv:2610.24579v1 作者元数据](https://arxiv.org/abs/2610.24579v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

**模型在静态桌面上成功，不代表能抓住移动中的目标。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| LIBERO-Dynamic | LIBERO-Dynamic: Benchmarking Robotic Manipulation in Dynamic Environments | 本文方法 / 基准的简称 |

## 为什么重要

- 模型在思考，目标还在移动。LIBERO-Dynamic把物体运动、实测推理延迟和动作队列放进同一评测：机器人思考时，物理世界继续运行。
- 开源结论：**已开源**（步骤 2.5，2026-11-01）。仓库可达（git ls-remote）。项目页 HTTP 200。
- 同期同组工作见 [动态评测、技能编译与环境潜变量适配：具身智能小站 11-01 期 56 篇阅读坐标](../overview/embodied-station-2026-11-01-56-papers-technology-map.md)。

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2610.24579](https://arxiv.org/abs/2610.24579) |
| **开源** | **已开源** |
| **要点** | 模型在静态桌面上成功，不代表能抓住移动中的目标。 |
| **文内指标** | 公众号转述：覆盖全部 40 项 LIBERO 任务，每个模型—执行配置 1,800 回合；同一 π₀.₅ 检查点在各自实测最佳动作时域下，异步 / 同步成功率为 48.4% / 43.1%（各自有限扫描中的最佳点）；结论限定于规定轨迹和标定延迟，复杂随机运动、时延抖动与更广泛真机任务仍待验证。 |

## 工程实践

- 在工程复现与系统集成中需明确实时预算、硬件接口/仿真环境版本与安全保护阈值，并按目标平台标定关键超参。

## 实验与评测

- 公众号转述：覆盖全部 40 项 LIBERO 任务，每个模型—执行配置 1,800 回合；同一 π₀.₅ 检查点在各自实测最佳动作时域下，异步 / 同步成功率为 48.4% / 43.1%（各自有限扫描中的最佳点）；结论限定于规定轨迹和标定延迟，复杂随机运动、时延抖动与更广泛真机任务仍待验证。
- **读法：** 本页为索引级摘要，依据公众号转述的官方摘要与仓库信息整理；逐项数字与 baseline 以原文 PDF 为准。

## 与其他工作对比

- 横向索引见 [动态评测、技能编译与环境潜变量适配：具身智能小站 11-01 期 56 篇阅读坐标](../overview/embodied-station-2026-11-01-56-papers-technology-map.md)；同 arXiv 不重复造页。

## 结论

**模型在思考，目标还在移动：结论限定于规定轨迹和标定延迟；复杂随机运动、时延抖动与更广泛真机任务仍待验证。**

1. 开源边界：**已开源** — 仓库可达（git ls-remote）。项目页 HTTP 200。
2. 核心机制：模型在静态桌面上成功，不代表能抓住移动中的目标。
3. 复现与选型前核对任务协议、硬件与基准口径，勿直接横比公众号摘录数字。


## 源码运行时序图

以下为按仓库入口（`renshaojie233/LIBERO-Dynamic`）推断的通用运行链路；入库日仅核实仓库可达，未逐文件阅读，具体脚本名以 README 为准。

```mermaid
sequenceDiagram
  participant U as 用户
  participant R as renshaojie233/LIBERO-Dynamic
  participant E as 环境 / 数据
  participant M as 模型 / 策略
  U->>R: clone + 安装依赖（README）
  U->>E: 准备基准 / 数据集或真机接口
  U->>R: 训练或加载预训练权重
  R->>M: 构建 LIBERO-Dynamic 模型
  U->>R: 运行评测脚本
  R->>E: 重置环境、取观测
  E-->>M: 观测
  M-->>E: 动作 / 预测
  R-->>U: 指标与日志
```
## 局限

- **主要边界：** 方法在极端未见分布、算力/传感硬件约束及跨本体迁移场景下仍存在性能退化风险，实际部署前需进行充分验证。

## 关联页面

- [simulation-evaluation-infrastructure](../concepts/simulation-evaluation-infrastructure.md)
- [vla](../methods/vla.md)
- [manipulation](../tasks/manipulation.md)
- [embodied-station-2026-11-01-56-papers-technology-map](../overview/embodied-station-2026-11-01-56-papers-technology-map.md)
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md) — 评测基准在选型闭环中的定位与取舍

## 参考来源

- [libero_dynamic_arxiv_2610_24579.md](../../sources/papers/libero_dynamic_arxiv_2610_24579.md)
- [wechat_embodied_station_56_papers_libero_dynamic_latency_eval_2026-11-01.md](../../sources/blogs/wechat_embodied_station_56_papers_libero_dynamic_latency_eval_2026-11-01.md)
- [arXiv:2610.24579](https://arxiv.org/abs/2610.24579)
- [libero_dynamic](../../sources/repos/libero_dynamic.md)
- [libero-dynamic](../../sources/sites/libero-dynamic.md)

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2610.24579)
- [项目页](https://renshaojie233.github.io/LIBERO-Dynamic/)
- [https://github.com/renshaojie233/LIBERO-Dynamic](https://github.com/renshaojie233/LIBERO-Dynamic)
