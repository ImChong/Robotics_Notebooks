---
type: entity
project_id: openai-chip-design-rtl-2026
project: https://openai.com/index/advancing-chip-design-with-our-models/
tags: [openai, chip-design, eda, rtl, coding-agent]
status: complete
updated: 2026-12-25
summary: "OpenAI 报告以模型重写 RTL 并用仿真/Yosys/EDA验证 PPA；生产 Jalapeño 向量/矩阵标准单元面积估计−13%/−10%，AMD GPU IP最高14% PPA，9881项RISC-V评估。"
related:
  - ../methods/coding-agent-verification-loops.md
  - ../methods/agent-tool-use-interface.md
  - ../methods/ai-model-serving-inference.md
  - ./paper-alphachip.md
  - ./openai-jalapeno.md
original:
  - ../../sources/blogs/openai_advancing_chip_design_20261118.md
sources:
  - ../../sources/blogs/openai_advancing_chip_design_20261118.md
  - ../../sources/blogs/openai_jalapeno_first_results_20260825.md
---

# Advancing chip design with OpenAI models：RTL 重写与验证

## 一句话定义

模型在 RTL 所描述的电路层探索逻辑共享、算术和流水线结构，使用仿真、等价性检查和 EDA 工具判断正确性与 PPA，而不是把模型自然语言输出直接送去制造。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| RTL | Register Transfer Level | 寄存器传输级电路描述 |
| PPA | Power, Performance, Area | 功耗、性能、面积 |
| IPC | Instructions per Cycle | 每周期完成指令数 |
| EDA | Electronic Design Automation | 芯片设计工具 |
| GPU IP | Graphics Processing Unit Intellectual Property | GPU 电路模块 |

## 为什么重要

这类 agent 工程回路的价值在于明确的程序化评测和反馈。仿真/等价性证明是接受修改的前置条件，不能为了更快而改变功能。

## 核心原理

| 项 | 内容 |
|---|---|
| 机构 | 开放人工智能公司（OpenAI）；AMD；Synopsys |
| 时间 | 2026-11-18 官方技术文章 |
| 任务 | 原有 SystemVerilog RTL 优化、从规范/接口模板写 RTL |
| 验证 | 仿真校验，隐藏 workload IPC，Yosys 估计最高频率；生产合作另使用 Synopsys EDA |
| 开源 | 两个 RISC-V 核原项目开源；文章的模型候选 RTL/评测 harness/量产设计未明确公开 |

候选 RTL 必须首先通过仿真校验，面积超过原核16倍也计为0；其它候选以隐藏 workloads 的 IPC 几何均值乘以 Yosys 估计最大时钟频率，得到预计每秒指令数，再以各核心最好观察值归一化为1。均值包含失败零分，故不是验证通过率或实际吞吐的独立比例。

```mermaid
flowchart LR
  Req["既有 RTL 或规格和接口模板"] --> Model["模型探索结构和流水线"]
  Model --> Cand["候选 SystemVerilog"]
  Cand --> Sim["仿真 / 功能验证"]
  Sim --> Gate检查通过且面积预算满足
  Gate -->|否| Score0["记为零分"]
  Gate -->|是| Perf["隐藏 workload IPC 与 Yosys 频率"]
  Perf --> Score["归一化 throughput"]
  Score --> Model
  Cand --> Signoff["生产路径独立 EDA / PPA 审核"]
```

## 源码运行时序图

不适用：文章仅披露实验设计与公开基核，尚未取得作者评测 harness、生成设计或商用 PPA 工具脚本；流程图表达报告中的实验口径，不是已复现源码。

## 实验与评测

作者报告 Jalapeño vector/matrix 标准单元面积分别减少约13%/10%；一个乘法器重写面积约−15%、2→1周期；加法器约−15%且仍2周期。AMD GPU IP 的 PPA 最高改善14%，部分改动进入制造设计；CPU 各块个位数改进；不是所有芯片性能+14%。

RISC-V 评测正文约112k tokens，原图精确共同横坐标108195附近，以下来自网页实际 Vega-Lite 数据（四图233个分组点的 n合计9881次评分）。

| 任务 | GPT-6.2 Astra mean | GPT-6 Astra mean |
|---|---:|---:|
| PicoRV32 RTL 优化 | 0.6431（n118） | 0.3172（n45） |
| Ibex RTL 优化 | 0.4662（n111） | 0.2790（n59） |
| PicoRV32 规格到RTL | 0.7267（n103） | 0.4096（n45） |
| Ibex 规格到RTL | 0.7564（n98） | 0.3634（n52） |

该分数是归一化估计 throughput，而非成功率。原文章同时指出规格到RTL任务可省去未测试到的额外功能，优势部分可能来自功能范围变化。

## 与其他工作对比

AlphaChip 是物理宏布局策略，不同输入/输出阶段；Jalapeño 运行芯片的吞吐/瓦与时延属于系统实测，不是 Yosys 报告。可借 [Coding Agent 验证闭环](../methods/coding-agent-verification-loops.md) 将正确性和性能证据分开。

## 工程实践

若尝试开源 RISC-V 基核，先冻结接口、要求、验证集、可比面积和时钟评估条件；将功能通过与优化性能分列，正式硬件仍需完成综合/时序/后布局验证与复核。未确认官方 RISC-V harness 或客户 RTL 开放，也未在本机执行综合。

## 局限与风险

面积上限16×较宽；Yosys 频率估算不是实际流片频率；模型从规范设计可能省略原有但未要求的功能。AMD PPA 改善是合作方公布口径，并不提供可审计原始数据。

## 关联页面

- [智能体测试和审核](../methods/coding-agent-verification-loops.md)
- [工具契约](../methods/agent-tool-use-interface.md)
- [推理服务评估](../methods/ai-model-serving-inference.md)
- [AlphaChip](./paper-alphachip.md)
- [执行器驱动链选型闭环](../queries/actuator-drive-chain-selection-loop.md)：板级设计的对应验收项是驱动板原理图、布线与负载下的实测。
- [Jalapeño](./openai-jalapeno.md)

## 参考来源

- [OpenAI 原始文章与图表数据核对](../../sources/blogs/openai_advancing_chip_design_20261118.md)
- [Jalapeño 首批实测报告](../../sources/blogs/openai_jalapeno_first_results_20260825.md)

## 推荐继续阅读

- [原文](https://openai.com/index/advancing-chip-design-with-our-models/)
- [PicoRV32](https://github.com/YosysHQ/picorv32)
- [Ibex](https://github.com/lowRISC/ibex)
