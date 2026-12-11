---
type: entity
project_id: llm-human-like-cognitive-bias-patterns
tags: [paper, llm, evaluation, benchmark]
status: complete
updated: 2026-12-10
venue: "npj Artificial Intelligence（作者发表列表所列）"
project: "https://liuaishan.github.io/publication.html"
summary: "记录大语言模型类人认知偏差论文的作者书目与相关逻辑推理题库。尚未获得全文，题库公开范围不等于论文评测协议。"
original: ../../sources/papers/llm-human-like-cognitive-bias-patterns.md
sources:
  - ../../sources/papers/llm-human-like-cognitive-bias-patterns.md
  - ../../sources/datasets/mca-cognitive-bias-datasets.md
related:
  - ../methods/ai-benchmark-evaluation.md
  - ../concepts/ai-agent-evaluation.md
  - ../queries/embodied-eval-benchmark-selection-loop.md
---

# Large Language Models Exhibit Human-Like Cognitive Bias Patterns · 大语言模型呈现类似人类的认知偏差模式

## 一句话定义

这是 Aishan Liu 等人关于大语言模型类人认知偏差的论文。已核实作者书目和所提供题库的结构，尚未找到可核验全文，不推测论文实验。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| LLM | Large Language Model | 大语言模型 |
| GRE | Graduate Record Examination | 此处使用语文推理部分的逻辑题 |
| LSAT | Law School Admission Test | 此处使用逻辑推理题 |
| SHS | Selective High School | 新南威尔士州选拔性高中入学测试的思维能力题 |

## 为什么重要

单次答错只说明该次输出不对。若要论证认知偏差，通常要比较控制了语义或正确答案的输入改动，并检验错误是否有方向性。这是设计评测的原则，不是对本文方法或结论的转述。

## 核心原理与已核实的资料边界

| 资料 | 核对结果 |
|---|---|
| 作者书目 | Aishan Liu、Yaoyuan Zhang、Siyuan Liang（前三位共同贡献）、Zonghao Ying、Gangyao Yang、Xianglong Liu、Dacheng Tao；作者列表注明 npj Artificial Intelligence、2026 |
| GRE | 132 行文本 CSV，另有各 100 行的两份 XLSX，扩展名虽为 CSV；文件合计 332 |
| LSAT | 两份文本 CSV，各 84 行，合计 168；README 指向 LSAC 官方资源 |
| SHS | 97 行文本 CSV；README 指向新南威尔士教育部门练习入口，并说明剔除几何题 |
| 发布范围 | 仓库可读，但未见评测代码、独立许可文件或权重。作者书目未给出可用的论文 / 代码链接；无法确认题库在论文中的完整角色 |

### 题库结构

下图是已核实的公开数据整理流程，不是论文实验流程或可运行实现。

```mermaid
flowchart LR
    G["GRE 逻辑题"] --> D["按来源分组的题干与选项"]
    L["LSAT Logical Reasoning"] --> D
    S["SHS Thinking Skills"] --> F["剔除几何题"]
    F --> D
    D --> A["发布题目文本及答案记录"]
```

## 工程实践

先按文件签名区分 CSV 和 XLSX，再读入题目与答案；不要把第一道题当表头。若做新实验，保留题源和原始题号，在同题内配对，另行登记各条件、模板和评测版本。这里没有实际调用模型。

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 评测与对比

597 是六份文件的数据行总和，不代表独立题目数、论文实验样本量或人类对照样本量。尚无一手全文证据可核实模型名单、偏差类型、实验对照与效果量。

## 结论

先保留书目和可核实的数据边界。待取得论文全文及补充材料，再确认论文如何利用题库，以及“类人”指的是行为统计相似、个体预测，还是其他实验定义。

## 局限与风险

- 题库包含既有考试题；用于新评测时需处理训练集泄漏、答案位置偏好与题源差异。题目可公开访问不等于有再分发许可。
- 取得完整的 Data Availability 声明前，不把所给仓库当作完整复现包，不直接外推到机器人行为。

## 关联页面与其他工作对比

[AI 模型与智能体基准评测](../methods/ai-benchmark-evaluation.md)涵盖输入、运行条件与评分；[智能体评测](../concepts/ai-agent-evaluation.md)还处理工具调用和状态。静态考试题可提供推理输入，但不能替代执行中产生的轨迹和状态证据。

- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md)：本文为纯文本认知偏差题库而非具身控制评测，用于对照「静态文本认知分数 ≠ 具身策略可执行动作」边界。

## 参考来源

- [作者发表列表](https://liuaishan.github.io/publication.html)
- [论文核对记录](../../sources/papers/llm-human-like-cognitive-bias-patterns.md)
- [题库与文件格式核对](../../sources/datasets/mca-cognitive-bias-datasets.md)

## 推荐继续阅读

先从[基准评测](../methods/ai-benchmark-evaluation.md)明确对照、指标和抽样，再用论文全文核实作者设计及数据来源。
