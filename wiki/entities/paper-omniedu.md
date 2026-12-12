---
type: entity
tags: [paper, education, language-model, open-source]
status: complete
updated: 2026-12-12
project_id: omniedu
arxiv: "2609.23088"
project: https://haolpku.github.io/Omni-Edu/
code: https://github.com/haolpku/Omni-Edu
related:
  - ./openmaic.md
  - ./openclaw.md
original: ../../sources/papers/final331-20261212-68.md
sources:
  - ../../sources/papers/final331-20261212-68.md
  - ../../sources/papers/omniedu.md
  - ../../sources/sites/omniedu.md
  - ../../sources/repos/omniedu.md
summary: "OmniEdu 是面向 K–12 学习和教学的开放模型族，使用能力导向数据构建及监督微调。"
---

# OmniEdu：面向学习与教学的开放基础模型

## 一句话定义

OmniEdu 是以学科解题、课程关联、学习诊断和教学引导为目标的 4B、9B、27B 教育模型族。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| SFT | Supervised Fine-Tuning | 监督微调 |
| LLM | Large Language Model | 大语言模型 |
| EM | Exact Match | 精确匹配指标 |
| FP8 | 8-bit Floating Point | 权重量化格式 |

## 为什么重要

教育辅助需要判断知识点和学生错误，并选择提示或解释；这些能力不能仅用最终答案正确率衡量。

## 流程总览

依据论文 v1 图 1 和第 3–4 节：

```mermaid
flowchart TB
    A["100 多个教育与通用来源"] --> B["能力分类与教育数据收集"]
    B --> C["规则清洗与评测去污染"]
    C --> D["大模型语义审核与改写"]
    D --> E["多样性选择与质量过滤"]
    E --> F["按 token 预算选择"]
    F --> G["教学指令分配与数据组装"]
    H["9048 条通用指令"] --> G
    G --> I["69999 条样本"]
    I --> J["4B / 9B / 27B 全参数 SFT"]
    J --> K["课程关联、解题与教学评测"]
```

## 核心原理

教育数据按学科能力、课程关联、诊断推理、教学行动和支架四类组织。约 134 万条教育候选样本经过规则清理、评测去污染、LLM 审核和改写、多样性及质量过滤，保留 60,951 条；再加入 9,048 条通用指令。样本按任务桶分配 20 种系统指令之一，以区分直接解题和引导式教学等行为。

论文使用 LlamaFactory 进行全参数 SFT，学习率为 5×10⁻⁶，序列长度 32,768，训练 3 个 epoch。

## 源码运行时序图

以下对应官方 SDK 的 `sdk/examples/quickstart.py`、`api.py` 与 `backends/openai_backend.py`，仅描述示例使用的远程服务路径。

```mermaid
sequenceDiagram
    actor User as 使用者
    participant Example as quickstart.py
    participant API as OmniEdu API
    participant Backend as OpenAIBackend
    participant Server as vLLM 服务
    User->>Example: 运行示例
    Example->>API: from_pretrained 并指定 base_url
    API->>Backend: 创建兼容接口后端
    Example->>API: chat 指定文本或图像和 task
    API->>API: 解析任务指令并组装消息
    API->>Backend: generate 消息与参数
    Backend->>Server: chat.completions.create
    Server-->>Backend: 返回生成结果
    Backend-->>API: Generation
    API-->>Example: ChatResponse
    Example->>API: close
```

服务需预先启动；上述图未将服务内部推理过程当作 SDK 中已核实的实现。

## 工程实践

官方项目提供权重、训练数据、数据处理与 SDK；4B FP8 权重下载约 5.14 GiB，实际显存还包括缓存、激活和服务开销。数据的各组成来源需分别检查使用条款。

## 实验与评测

论文 v1 报告 OmniEdu-27B 在 K12-Bench 为 63.12% EM / 76.69% F1，MathFish 为 85.89%，MathTutorBench Scaffold 胜率为 78.74%，LongTutor Teaching 为 3.02。与各自基础模型相比，三个规模的教育评测汇总指标均提升；排名限于论文的评测模型和设置。

## 与其他工作对比

| 对象 | 差异 |
|---|---|
| 同规模基础模型 | 论文报告三个规模的教育评测汇总指标均高于各自基础模型；差异来自教育数据整理与 SFT，而非新架构 |
| [OpenMAIC](./openmaic.md) | 多智能体课堂生成应用系统；OmniEdu 是模型层，可作为此类应用的底座之一 |
| [OpenClaw](./openclaw.md) | 应用编排层参照；OmniEdu 通过 SDK 或 OpenAI 兼容服务被调用，本身不提供编排 |

## 原文边界核对

附录表 12 中，27B 教学均分从基座的 2.74 提高到 3.02，但同表诊断 F1 从 38.41% 降到 30.58%，诊断准确率反而从 51.78% 升到 54.04%。

同一教育基准的子指标也会反向变化；这些分数不等于真实课堂学习收益。公开权重、数据与 SDK 入口不等于已复跑训练；上游数据仍需单独核对许可。

## 结论

能力导向的教育数据整理与 SFT 在论文报告的基准上改善了多个教育任务。

- 评估教学引导时，应同时观察支架、反馈和诊断指标。
- 模型可能生成错误内容，实际教学使用需要审核。
- 基准成绩不能单独证明真实课堂学习收益。

## 局限与风险

论文对比中部分模型在含图题目上只接收文本，跨模型比较需考虑输入差异。LongTutor 知识状态诊断仍有明显错误。正文与附录已核对；未运行上游完整 CI 或复跑训练。

## 关联页面

- [OpenMAIC](./openmaic.md) — 面向课堂生成的应用系统。
- [OpenClaw](./openclaw.md) — 可作为不同应用编排层的参照。
- [AI Model and Agent Benchmark Evaluation · AI 模型与智能体基准评测](../methods/ai-benchmark-evaluation.md)：OmniEdu 在 K12-Bench、MathFish、MathTutorBench 与 LongTutor 等多维度教学基准上对比评测了不同参数规模模型。
- [AI Model Inference and Serving · AI 模型推理与服务部署](../methods/ai-model-serving-inference.md)：OmniEdu 官方 SDK 通过 OpenAIBackend 对接 vLLM 推理服务并提供 FP8 量化权重以支撑不同显存预算部署。

## 参考来源

- [固定一手资料核对](../../sources/papers/final331-20261212-68.md)

- [论文归档](../../sources/papers/omniedu.md)
- [项目主页归档](../../sources/sites/omniedu.md)
- [官方代码归档](../../sources/repos/omniedu.md)

## 推荐继续阅读

- [论文 v1](https://arxiv.org/pdf/2609.23088)
- [官方代码及部署说明](https://github.com/haolpku/Omni-Edu)
