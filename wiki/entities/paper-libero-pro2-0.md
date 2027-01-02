---
type: entity
project_id: libero-pro2-0
tags:
  - paper
  - benchmark
  - evaluation
status: complete
updated: 2027-01-02
original: ../../sources/papers/libero_pro2_0_arxiv_2610_24587.md
arxiv: "2610.24587"
project: https://racingemperor.github.io/LIBERO-Pro2.0/
code: https://github.com/LIBERO-Pro-Team/LIBERO-Pro2.0
related:
  - ../concepts/simulation-evaluation-infrastructure.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
  - ../overview/embodied-station-2026-11-01-56-papers-technology-map.md
  - ../queries/embodied-eval-benchmark-selection-loop.md
sources:
  - ../../sources/papers/libero_pro2_0_arxiv_2610_24587.md
  - ../../sources/repos/libero_pro2_0.md
  - ../../sources/sites/libero-pro2-0.md
  - ../../sources/blogs/wechat_embodied_station_56_papers_libero_dynamic_latency_eval_2026-11-01.md
summary: "LIBERO-Pro2.0（arXiv:2610.24587）：LIBERO-Pro2.0把静态变化和运行中干预纳入统一评测，覆盖环境、观测、动作及语言等维度；多类策略普遍退化，提示训练和验收都应检查扰动恢复。"
authors:
  - "Xueyang Zhou"
  - "Yangming Xu"
  - "Qianjiang Li"
  - "Guiyao Tie"
  - "Junhao Wu"
  - "Ziheng Huang"
  - "Guowen Zhang"
  - "Zhijie Yuan"
  - "Di Wu"
  - "Duanfeng Chu"
  - "Pan Zhou"
  - "Lichao Sun"
  - "Yongchao Chen"
---

# LIBERO-Pro2.0（arXiv:2610.24587）

**LIBERO-Pro2.0**（*LIBERO-Pro2.0: A Benchmark for Evaluating the Robustness of Embodied Foundation Models*，[arXiv:2610.24587](https://arxiv.org/abs/2610.24587)，[项目页](https://racingemperor.github.io/LIBERO-Pro2.0/)，[代码](https://github.com/LIBERO-Pro-Team/LIBERO-Pro2.0)）来自 [具身智能小站 2026-11-01 盘点](../../sources/blogs/wechat_embodied_station_56_papers_libero_dynamic_latency_eval_2026-11-01.md)，属「评测与基准」组。

> 署名核对（2027-01-02）：[arXiv:2610.24587v1 作者元数据](https://arxiv.org/abs/2610.24587v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

**LIBERO-Pro2.0把静态变化和运行中干预纳入统一评测，覆盖环境、观测、动作及语言等维度；多类策略普遍退化，提示训练和验收都应检查扰动恢复。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| LIBERO-Pro2.0 | LIBERO-Pro2.0: A Benchmark for Evaluating the Robustness of Embodied Foundation Models | 本文方法 / 基准的简称 |

## 为什么重要

- 静态高分之外，测试执行中受扰。
- 开源结论：**已开源**（步骤 2.5，2026-11-01）。仓库可达（git ls-remote）。项目页 HTTP 200。
- 同期同组工作见 [动态评测、技能编译与环境潜变量适配：具身智能小站 11-01 期 56 篇阅读坐标](../overview/embodied-station-2026-11-01-56-papers-technology-map.md)。

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2610.24587](https://arxiv.org/abs/2610.24587) |
| **开源** | **已开源** |
| **要点** | LIBERO-Pro2.0把静态变化和运行中干预纳入统一评测，覆盖环境、观测、动作及语言等维度；多类策略普遍退化，提示训练和验收都应检查扰动恢复。 |
| **文内指标** | 公众号未给具体数字，本页不引用。 |

## 源码运行时序图

以下为按仓库入口（`LIBERO-Pro-Team/LIBERO-Pro2.0`）推断的通用运行链路；入库日仅核实仓库可达，未逐文件阅读，具体脚本名以 README 为准。

```mermaid
sequenceDiagram
  participant U as 用户
  participant R as LIBERO-Pro-Team/LIBERO-Pro2.0
  participant E as 环境 / 数据
  participant M as 模型 / 策略
  U->>R: clone + 安装依赖（README）
  U->>E: 准备基准 / 数据集或真机接口
  U->>R: 训练或加载预训练权重
  R->>M: 构建 LIBERO-Pro2.0 模型
  U->>R: 运行评测脚本
  R->>E: 重置环境、取观测
  E-->>M: 观测
  M-->>E: 动作 / 预测
  R-->>U: 指标与日志
```

## 实验与评测

- 公众号未给具体数字，本页不引用。
- **读法：** 本页为索引级摘要，依据公众号转述的官方摘要与仓库信息整理；逐项数字与 baseline 以原文 PDF 为准。

## 工程实践

- 套件将初始化分布偏移（S01–S22）与阶段触发的运行期干扰（D01–D20）解耦，评测时可结合 live/freeze 视觉对照检验策略是否真正利用闭环反馈恢复，而非开环背诵动作块（action chunk）。

## 局限与风险

- 尽管模型标称 LIBERO 成功率可达 63.8%–98.5%，引入组合静态/动态干扰后普遍大幅退化；且当前基准聚焦 LIBERO 桌面仿真任务，真机动力学与传感器延迟仍需独立标定。

## 与其他工作对比

- 横向索引见 [动态评测、技能编译与环境潜变量适配：具身智能小站 11-01 期 56 篇阅读坐标](../overview/embodied-station-2026-11-01-56-papers-technology-map.md)；同 arXiv 不重复造页。

## 结论

**静态高分之外，测试执行中受扰：LIBERO-Pro2.0把静态变化和运行中干预纳入统一评测，覆盖环境、观测、动作及语言等维度；多类策略普遍退化，提示训练和验收都应检查扰动恢复。**

1. 开源边界：**已开源** — 仓库可达（git ls-remote）。项目页 HTTP 200。
2. 核心机制：LIBERO-Pro2.0把静态变化和运行中干预纳入统一评测，覆盖环境、观测、动作及语言等维度；多类策略普遍退化，提示训练和验收都应检查扰动恢复。
3. 复现与选型前核对任务协议、硬件与基准口径，勿直接横比公众号摘录数字。

## 关联页面

- [simulation-evaluation-infrastructure](../concepts/simulation-evaluation-infrastructure.md)
- [vla](../methods/vla.md)
- [manipulation](../tasks/manipulation.md)
- [embodied-station-2026-11-01-56-papers-technology-map](../overview/embodied-station-2026-11-01-56-papers-technology-map.md)
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md) — 评测基准在选型闭环中的定位与取舍

## 参考来源

- [libero_pro2_0_arxiv_2610_24587.md](../../sources/papers/libero_pro2_0_arxiv_2610_24587.md)
- [wechat_embodied_station_56_papers_libero_dynamic_latency_eval_2026-11-01.md](../../sources/blogs/wechat_embodied_station_56_papers_libero_dynamic_latency_eval_2026-11-01.md)
- [arXiv:2610.24587](https://arxiv.org/abs/2610.24587)

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2610.24587)
- [项目页](https://racingemperor.github.io/LIBERO-Pro2.0/)
- [https://github.com/LIBERO-Pro-Team/LIBERO-Pro2.0](https://github.com/LIBERO-Pro-Team/LIBERO-Pro2.0)
