---
type: entity
status: complete
project_id: repo-lordog-dive-into-llms
updated: '2026-12-10'
tags:
- repo
- github
summary: Lordog/dive-into-llms 的独立仓库级详情；涵盖大模型微调、提示工程、知识编辑、数学推理、水印与安全攻防、多模态、GUI Agent 与 RLHF 的 11 章课程实践教程仓库。
code: https://github.com/Lordog/dive-into-llms
repository_owner: Lordog
original:
- ../../sources/repos/repo-lordog-dive-into-llms.md
sources:
- ../../sources/repos/repo-lordog-dive-into-llms.md
related:
- ../methods/ai-benchmark-evaluation.md
- ../methods/engineering-simulation-workflow.md
---

# dive-into-llms 仓库详情 | Lordog/dive-into-llms

## 一句话定义

`Lordog/dive-into-llms` 是《动手学大模型（Dive into LLMs）》系列中文编程实践教程仓库，以课程课件（PDF）、实验手册（Markdown）与分章 Jupyter Notebook（`.ipynb`）形式覆盖大语言模型全流程核心实验。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| SFT | Supervised Fine-Tuning | 有监督微调，第 1 章文本分类与第 4/9 章模型蒸馏及 GUI Agent 构建的核心阶段 |
| RLHF | Reinforcement Learning from Human Feedback | 基于人类反馈的强化学习，第 11 章采用 TRL `PPOTrainer` 与情感奖励模型实现 |
| CoT / PoT | Chain-of-Thought / Program-of-Thought | 第 2 章介绍的自然语言思维链与程序思维链推理提示技术 |
| MLLM | Multimodal Large Language Model | 第 8 章讨论的多模态大模型（以 NExT-GPT 等任意模态交互系统为例） |

## 为什么重要

在具身智能与机器人大模型研发中，团队常需快速上手 Hugging Face Transformers 微调、API 提示工程、VLM 驱动的 GUI/桌面智能体构建、多模态对齐与智能体安全评估。该教程以高校实验课形式把上述分散生态工具（`transformers`、`trl`、`vllm`、`LLaMA-Factory`、`EasyEdit`、`EasyJailbreak`、`R-Judge`）串联为可按章拆解复现的中文实践指南。

## 核心机制与资料入口

教程在 `documents/chapter1` 至 `documents/chapter11` 下按专题组织为 11 个相对独立的实验单元（每章配有讲义 `.pdf`、说明 `README.md` 与实践 `.ipynb`）：

1. **基础微调与推理（Ch.1–Ch.4）**：预训练模型微调与 Gradio 部署（`transformers` 解耦与集成版）、DashScope/OpenAI API 提示工程与思维链、基于 `EasyEdit`（ROME/MEMIT）的知识编辑，以及基于 `DeepMath-103K` 与 `Qwen2.5-Math-1.5B` 的数学推理蒸馏（Ch.4 注明需 >= 40GB 显存 GPU）。
2. **安全、隐私与鲁棒性（Ch.5–Ch.7）**：基于 `X-SIR` 代码库的文本水印（KGW/SIR）、基于 `EasyJailbreak` 的越狱攻击评估（Selector/Mutator/Constraint/Evaluator），以及基于 GPT-2 与霍夫曼/FLC 编码的文本隐写实验。
3. **多模态、智能体与对齐（Ch.8–Ch.11）**：多模态大模型框架剖析（Ch.8）、依托 `Qwen2-VL-7B-Instruct` 与 `LLaMA-Factory` 微调 GUI 智能体（Ch.9，`OS-Kairos` 数据）、基于 `R-Judge` 基准评测开放场景智能体安全风险（Ch.10），以及基于 `trl` `PPOTrainer` + DistilBERT 奖励模型微调 GPT-2 的 RLHF 实验（Ch.11）。

### 课程单元组织

```mermaid
flowchart LR
    Base["Ch.1-4: SFT 微调 / 提示学习 / 知识编辑 / 数学蒸馏"] --> Safety["Ch.5-7: 水印 / 越狱攻击 / 隐写术"]
    Safety --> Agent["Ch.8-11: MLLM / GUI Agent / 智能体安全 / RLHF"]
```

## 源码运行时序图

**不适用**：本仓库为按章组织的课程教程与教学实验仓库（主目录不含 `pyproject.toml`/`setup.py`/`Makefile` 或统一可执行软件包入口），各章实验以独立 Jupyter Notebook（`.ipynb`）或引用外部第三方仓库（如 `EasyEdit`、`EasyJailbreak`、`LLaMA-Factory`、`X-SIR`）的方式分别运行。

## 工程实践

- **按章隔离环境**：各章依赖版本与显存需求差异较大（例如 Ch.4 数学 SFT 需 40GB+ 显存与 `vllm`，Ch.11 RLHF 实测使用单卡 A800-80GB 约 35 分钟），建议每章使用独立 Conda 虚拟环境按各章 `README.md` 与 `requirements.txt` 配置。
- **外部资源依赖**：多数章节依赖从 Hugging Face（国内可配 `hf-mirror`）、Kaggle、网盘或外部 GitHub 仓库拉取数据集、模型权重与框架代码，部分云端网盘或 API 服务具有时效性与额度限制。

## 局限

- 本页基于固定提交 `f84c04268794` 的根目录与全部 11 章 `README.md` 静态核对，未逐个解析或执行 `.ipynb` Notebook 与 `.pdf` 讲义文件。
- 仓库未附带独立开源许可证（`license` 为空），虽声明属公益免费教程，但对教程中引用的第三方代码库（如 `trl`、`LLaMA-Factory`、`EasyEdit`）及模型权重仍须遵守各自原始许可条款。

## 关联页面

- [ai-benchmark-evaluation](../methods/ai-benchmark-evaluation.md)
- [engineering-simulation-workflow](../methods/engineering-simulation-workflow.md)

## 参考来源

- [上游 GitHub](https://github.com/Lordog/dive-into-llms)
- [核对的 README](https://github.com/Lordog/dive-into-llms/blob/f84c04268794ef94f8949808bbc14ab8636763a0/README.md)
- [Ch.1 微调与部署](https://github.com/Lordog/dive-into-llms/blob/f84c04268794ef94f8949808bbc14ab8636763a0/documents/chapter1/README.md)
- [Ch.9 GUI 智能体](https://github.com/Lordog/dive-into-llms/blob/f84c04268794ef94f8949808bbc14ab8636763a0/documents/chapter9/README.md)
- [Ch.11 RLHF 实验](https://github.com/Lordog/dive-into-llms/blob/f84c04268794ef94f8949808bbc14ab8636763a0/documents/chapter11/README.md)
- [档案与版本信息](../../sources/repos/repo-lordog-dive-into-llms.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
