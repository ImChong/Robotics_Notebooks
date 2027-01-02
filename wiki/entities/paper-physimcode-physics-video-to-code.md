---
type: entity
project_id: physimcode-physics-video-to-code
tags:
  - paper
  - benchmark
  - video-to-code
  - physics
  - simulation
status: complete
updated: 2027-01-02
arxiv: "2610.15722"
project: https://sourajakundu.github.io/PhySimCode/
code: https://github.com/SourajaKundu/PhySimCode
related:
  - ../concepts/video-as-simulation.md
  - ../concepts/simulation-evaluation-infrastructure.md
  - ./paper-video2world-coding-agents-benchmark.md
  - ../overview/embodied-station-2026-10-14-41-papers-technology-map.md
sources:
  - ../../sources/papers/physimcode_physics_video_to_code_arxiv_2610_15722.md
  - ../../sources/repos/physimcode_physics_video_to_code.md
  - ../../sources/sites/physimcode-physics-video-to-code.md
  - ../../sources/blogs/wechat_embodied_station_41_papers_streamingwam_2026-10-14.md
summary: "PhySimCode（arXiv:2610.15722）：要求模型从原始视频恢复物理规律、参数并生成可运行仿真代码；分别评规律、仿真等价性、可执行性与参数恢复。"
original:
  - ../../sources/papers/next500-20261212-rank-313.md
authors:
  - "Souraja Kundu"
  - "Aditya Gupta"
  - "Joel Julin"
  - "Yizhou Zhao"
  - "Liuyue Xie"
  - "Laszlo A. Jeni"
institutions: [cmu, amazon]
---

# PhySimCode（arXiv:2610.15722）

**PhySimCode**（*PhySimCode: A Benchmark and Evaluation Method for Physics Video to Code Generation*，[arXiv:2610.15722](https://arxiv.org/abs/2610.15722)，[项目页](https://sourajakundu.github.io/PhySimCode/)，[代码](https://github.com/SourajaKundu/PhySimCode)）来自 [具身智能小站 2026-10-14 盘点](../../sources/blogs/wechat_embodied_station_41_papers_streamingwam_2026-10-14.md)，属「世界模型与记忆」组。

> 署名核对（2027-01-02）：[arXiv:2610.15722v1 作者元数据](https://arxiv.org/abs/2610.15722v1)，论文标题与本节点或对应原文归档一致；[同版本原文署名区](https://arxiv.org/html/2610.15722v1) 中明确匹配的已注册机构：Carnegie Mellon University、Amazon。仅计可从明确署名字段归一的机构，未核实全部单位或逐作者关系，不根据邮箱、资助、产品名推断。

## 一句话定义

**要求模型从原始视频恢复物理规律、参数并生成可运行仿真代码；分别评规律、仿真等价性、可执行性与参数恢复。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| V2C | Video-to-Code | 视频到代码生成 |
| Sim | Simulation | 仿真 |
| LLM | Large Language Model | 大语言模型 |

## 工程实践

单一视觉指标与正确物理机制不可互代；模型裁判的一致性也不等同于真实物理验证。

## 局限与风险

单一视觉指标与正确物理机制不可互代；模型裁判的一致性也不等同于真实物理验证。

## 为什么重要

- 会描述物理不等于会重建动力学；需要可执行的评测。
- 开源结论：**已开源**（步骤 2.5，2026-10-14）。仓库可达。
- 同期同组工作见 [流式动作块与世界模型记忆：具身智能小站 10-14 期 41 篇阅读坐标](../overview/embodied-station-2026-10-14-41-papers-technology-map.md)。

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2610.15722](https://arxiv.org/abs/2610.15722) |
| **开源** | **已开源** |
| **要点** | 基准 + 多维评测方法。 |
| **文内指标** | 以原文为准。 |

## 源码运行时序图

以下为按仓库入口（`SourajaKundu/PhySimCode`）推断的通用运行链路；入库日仅核实仓库可达，未逐文件阅读，具体脚本名以 README 为准。

```mermaid
sequenceDiagram
  participant U as 用户
  participant R as SourajaKundu/PhySimCode
  participant E as 环境 / 数据
  participant M as 模型 / 策略
  U->>R: clone + 安装依赖（README）
  U->>E: 准备基准 / 数据集或真机接口
  U->>R: 训练或加载预训练权重
  R->>M: 构建 PhySimCode 模型
  U->>R: 运行评测脚本
  R->>E: 重置环境、取观测
  E-->>M: 观测
  M-->>E: 动作 / 预测
  R-->>U: 指标与日志
```

## 实验与评测

- 以原文为准。
- **读法：** 本页为索引级摘要，依据公众号转述的官方摘要与仓库信息整理；逐项数字与 baseline 以原文 PDF 为准。

## 与其他工作对比

- 横向索引见 [流式动作块与世界模型记忆：具身智能小站 10-14 期 41 篇阅读坐标](../overview/embodied-station-2026-10-14-41-papers-technology-map.md)；同 arXiv 不重复造页。

## 结论

**视频→仿真评测必须跑代码；只比描述会高估模型。**

1. 开源边界：**已开源** — 仓库可达。
2. 核心机制：基准 + 多维评测方法。
3. 复现与选型前核对任务协议、硬件与基准口径，勿直接横比公众号摘录数字。

## 关联页面

- [video-as-simulation](../concepts/video-as-simulation.md)
- [simulation-evaluation-infrastructure](../concepts/simulation-evaluation-infrastructure.md)
- [paper-video2world-coding-agents-benchmark](./paper-video2world-coding-agents-benchmark.md)
- [embodied-station-2026-10-14-41-papers-technology-map](../overview/embodied-station-2026-10-14-41-papers-technology-map.md)
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md) — 本页属 ② 世界模型 / 物理推演保真度一侧：评的是从视频恢复物理规律与可运行仿真代码，而非策略成功率
- [AI Model and Agent Benchmark Evaluation · AI 模型与智能体基准评测](../methods/ai-benchmark-evaluation.md)：建立从原始物理视频恢复动力学规律并生成可运行代码的基准，从规律、可执行性与参数恢复多维度评测模型能力。
- [Engineering Simulation and Verification Workflow · 工程仿真建模与验证流程](../methods/engineering-simulation-workflow.md)：通过可执行仿真等价性与物理参数恢复检验视频到代码重建的动力学保真度，呼应工程仿真建模的闭环核验要求。

## 参考来源

- [physimcode_physics_video_to_code_arxiv_2610_15722.md](../../sources/papers/physimcode_physics_video_to_code_arxiv_2610_15722.md)
- [wechat_embodied_station_41_papers_streamingwam_2026-10-14.md](../../sources/blogs/wechat_embodied_station_41_papers_streamingwam_2026-10-14.md)
- [arXiv:2610.15722](https://arxiv.org/abs/2610.15722)

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2610.15722)
- [项目页](https://sourajakundu.github.io/PhySimCode/)
- [https://github.com/SourajaKundu/PhySimCode](https://github.com/SourajaKundu/PhySimCode)


## 一手证据核对：表 1–5 与评判协议

物理视频到代码评测将视觉复现、物理合理性和参数拟合分别评价，还使用人类判断与模型评审两套口径。

单一视觉指标与正确物理机制不可互代；模型裁判的一致性也不等同于真实物理验证。

- [原文核对归档](../../sources/papers/next500-20261212-rank-313.md)。
