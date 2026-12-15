---
type: entity
project_id: tencent-hy4
project: "https://hunyuan.tencent.com/research/hy4?langVersion=zh"
code: "https://github.com/Tencent-Hunyuan/Hy4-preview"
tags: [llm, agent, tencent, inference]
status: complete
updated: 2026-12-15
summary: "腾讯混元 Hy4 系列面向长程智能体与生产力任务；预览版公开 MoE 架构、权重和微调代码，正式版加入视觉理解。"
sources:
  - ../../sources/repos/tencent-hy4.md
  - ../../sources/repos/tencent-hy4-preview.md
  - ../../sources/sites/tencent-hy4.md
original:
  - ../../sources/repos/tencent-hy4.md
  - ../../sources/repos/tencent-hy4-preview.md
---

# Tencent Hy4（腾讯混元 Hy4）

## 一句话定义

Hy4 是腾讯混元面向长程智能体和生产力任务的模型系列；正式版和公开权重的 preview 应分别阅读。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| MoE | Mixture of Experts | 每个 token 路由到部分专家 |
| DSA | DeepSeek Sparse Attention | 预览版注意力模块采用的稀疏注意力 |
| MTP | Multi-Token Prediction | 预览版用于投机解码的额外预测层 |
| SFT | Supervised Fine-Tuning | 使用示范数据的监督微调 |

## 为什么重要

预览版与正式版共用语言主干的若干规格，草稿器和输入模态有所不同。部署时按所选权重核对推理实现、模板和视觉资源。

## 核心机制与版本边界

| 项目 | 信息 |
|------|------|
| 机构 | 腾讯混元团队 |
| 预览版 | 2026-08-28；主干 770B 参数、每 token 激活 49B；1M 上下文，以上不含额外 MTP 层 |
| 正式版 | 2026-11-04 发布；腾讯云介绍称首次加入视觉理解，并加强长程任务、指令遵循与深度研究 |
| 开放状态 | preview 权重及微调公开；正式版发布指令版、指令 FP8 和预训练基座，使用 Tencent Hy License |

预览版包含 78 层：首层 dense FFN，其余 77 层为 MoE，每层 256 个路由专家和 1 个共享专家，每 token 选 8 个路由专家及共享专家。注意力采用 Gated DSA 与 IndexCache，残差路径使用 iHC。MTP 另有 10B 总参数、0.7B 激活参数。以上均仅据 preview README，不外推至正式版。

## 项目流程图

正式版在语言模型前端加入动态图像分辨率 ViT 与多模态适配器。DFly2 是独立的 5 层、3.3B 草稿器，重用正式版稀疏注意力的 KV 与索引。预览版的 MTP 参数不计入正式版规格。

```mermaid
flowchart LR
    text["文本输入"] --> tok["文本 token"]
    media["图像或视频帧"] --> vit["ViT 与适配器"]
    vit --> llm["Hy4 语言主干"]
    tok --> llm
    llm --> cache["稀疏 KV 缓存与索引"]
    cache --> draft["DFly2 草稿"]
    draft --> verify["正式模型验证、生成输出"]
    llm --> verify
```

## 源码运行时序图

时序以 [正式版固定提交](../../sources/repos/tencent-hy4.md) 的 DeepSpeed 视觉语言微调链为准。旧 preview 单模态训练入口见[预览版源码归档](../../sources/repos/tencent-hy4-preview.md)。

```mermaid
sequenceDiagram
    participant U as 训练者
    participant S as train_vl.sh
    participant T as train_vl.py
    participant P as AutoProcessor
    participant M as 图文模型
    participant H as Transformers Trainer
    U->>S: 指定权重与多模态 JSONL
    S->>T: DeepSpeed 启动训练进程
    T->>P: 载入文本、图像与视频处理器
    T->>M: AutoModelForImageTextToText 加载权重
    T->>T: make_vl_data_module 构造数据集和整理器
    T->>H: 建立 Trainer 并训练
    H->>M: 执行监督微调
```

## 工程实践与局限

- 对话服务的示例对应正式指令版或指令 FP8；正式基座是预训练权重。视觉输入按所用引擎、模型和处理器版本核对。
- 正式版 README 的 770B/49B 指语言骨干；视觉编码器和 DFly2 分列。多模态显存和吞吐还受视觉输入量及上下文影响。
- 预览版内部盲测与正式版不同任务的结果应分别阅读，本文未独立重跑模型评测。发布仓库提供微调样例，推理依赖 vLLM/SGLang 及相应模型实现。
- 独立安全系统卡入口见来源归档，当前未取得全文，本文仅核对模型与公开实现。

## 关联页面

- [LLM 推理显存估算](../concepts/llm-inference-vram-estimation.md)
- [AI Agent 评测](../concepts/ai-agent-evaluation.md)
- [Agent Planning and Feedback Loops · 智能体规划与反馈执行](../methods/agent-planning-feedback.md)：Hy4 系列面向长程智能体与深度研究任务，为需要长上下文维持、指令遵循与多步反馈迭代的智能体执行循环提供模型底座。
- [AI Model Inference and Serving · AI 模型推理与服务部署](../methods/ai-model-serving-inference.md)：其预览版采用 MoE 稀疏激活、Gated DSA 稀疏注意力与 MTP 投机解码层，在长上下文推理服务中面向计算效率与吞吐优化。

## 参考来源

- [正式版权重及实现归档](../../sources/repos/tencent-hy4.md)

- [预览版仓库归档](../../sources/repos/tencent-hy4-preview.md)
- [正式版与预览版官方资料](../../sources/sites/tencent-hy4.md)
- [预览版 README](https://github.com/Tencent-Hunyuan/Hy4-preview/blob/509799be8cc7bfeb63353e7322b2daddf7f73a28/README.md)

## 推荐继续阅读

- [预览版微调说明](https://github.com/Tencent-Hunyuan/Hy4-preview/blob/509799be8cc7bfeb63353e7322b2daddf7f73a28/finetune/README.md)
