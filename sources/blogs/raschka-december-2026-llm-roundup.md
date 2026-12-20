# Raschka 2026 年 12 月 LLM 研究月报 / December 2026 LLM Research Roundup

- **作者：** Sebastian Raschka
- **发表：** 2026-12-19
- **原文：** https://magazine.sebastianraschka.com/p/roundup-looped-transformers-qwen4
- **类型：** 作者公开研究笔记合集，含作者自行测得的 DGX Spark 实验；不是模型发布方的统一评测报告。
- **核对范围：** 通读公开正文，从开篇、按日期排列的技术笔记到文末个人阅读记录；核对技术图的正文说明、图注及 12 月 17 日更新。未把外链的独立文章、留言和互动投票当成本篇正文。
- **通读：** 已完成

## 证据清单

- [Qwen 官方模型卡](https://huggingface.co/Qwen/Qwen4-35B-A3B)核对主模型、嵌入、MTP 的参数口径；[作者实测笔记](https://sebastianraschka.com/blog/2026/good-morning-qwen4.html)给出设备与 RAM 测量条件。
- [Inkling 2 Mini Base 模型卡](https://huggingface.co/thinkingmachines/Inkling-2-Mini-Base)确认固定三遍；[可变循环研究权重](https://huggingface.co/thinkingmachines/TML-d24-varloop-research)是另一个检查点，不应把作者跑分直接归给固定版。
- [AA Progress Index v1](https://artificialanalysis.ai/evaluations/artificial-analysis-progress-index)是跨发布日期的比较尺度；与按版本变化的 Intelligence Index、分别使用各自 Harness 的 Coding Agent Index 不是同一榜。
- [DeepSeek 1214 官方模型卡](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)是原文替换两项 Terminal-Bench 分数时使用的来源。替换后得分是作者的重算，不是 AA 复测。
