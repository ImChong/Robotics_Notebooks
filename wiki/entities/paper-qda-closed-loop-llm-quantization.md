---
type: entity
project_id: qda-closed-loop-llm-quantization
arxiv: "2611.23388"
code: https://github.com/humanfia/qda
tags: [paper, llm, quantization, inference, coding-agent, mit, nvidia]
status: complete
updated: 2026-11-30
summary: "QDA 用智能体在固定部署精度与算子契约下搜索 PTQ 配方，通过冻结参考的输出 KL、长生成检查和最终留出评测分层验证。"
related:
  - ../methods/ai-model-compression.md
  - ../methods/ai-model-serving-inference.md
  - ../methods/coding-agent-verification-loops.md
  - ./paper-macaq.md
  - ../../roadmap/depth-model-architecture.md
sources:
  - ../../sources/papers/qda-arxiv-2611-23388.md
  - ../../sources/sites/qda-han-lab.md
  - ../../sources/repos/humanfia-qda.md
original:
  - ../../sources/papers/qda-arxiv-2611-23388.md
---

# QDA: Closed-Loop LLM Quantization Design with Agents｜编码智能体闭环设计大模型量化配方

## 一句话定义

**QDA 让编码智能体在已选定的量化精度和服务内核下，反复构建、评分、修订训练后量化配方，最终交付标准格式的模型权重。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| LLM | Large Language Model | 大语言模型 |
| PTQ | Post-Training Quantization | 训练后量化，在已有权重上定标、舍入或调优 |
| KL | Kullback–Leibler Divergence | 本文比较原模型与量化模型的下一 token 分布 |
| MoE | Mixture of Experts | 每个 token 只路由至部分专家 |
| W4A4 | 4-bit Weights and 4-bit Activations | 此处指采用 NVFP4 的量化路径，不表示模型每个模块均为 4 位 |
| TP | Tensor Parallelism | 评测时沿张量维度跨卡切分模型 |

## 核心信息

| 项目 | 内容 |
|---|---|
| 作者 | Xingyang Li、Tianlang Zhao、Song Han、Ligeng Zhu |
| 机构 | 麻省理工学院（MIT）、英伟达（NVIDIA） |
| 版本 | [arXiv:2611.23388v1](https://arxiv.org/abs/2611.23388v1)，2026-11-17 UTC |
| 开放资源 | 官方 Apache-2.0 实现、公开权重及部分配方输入；GLM 权重卡注明该模型量化配方未公开 |

## 为什么重要

同一项变换可能帮助一款模型、却损害另一款；同一模型换比特数也可能改变最佳配方。QDA 把筛选从人工试错变成可复盘的预算内实验。对机器人上层语言模型，它提供[压缩与精度验收](../methods/ai-model-compression.md)的方法参考，不是低层控制或真机性能证据。

## 核心原理与流程

1. **固定契约，搜索配方。** 先定目标位宽、格式与服务算子，再组合变换、舍入、尺度及调优、校准数据。库在共同接口下实现 21 种方法；例如用共享的批量分解降低 MoE 的逐专家 GPTQ 构建开销，或用服务核真实存储的 FP8 尺度选择权重码。
2. **先代理打分，再检查生成。** 评估端保留原模型在固定轨迹上的 top-128 token 与尾部总概率，在 vLLM 内比较同一前缀的候选输出。论文的 44 组配对中，KL 与最终质量排序的方向一致率为 82%，逐层误差为 73%；搜到低 KL 仍可能在自由生成时重复或超长。Qwen3.6 W4A16 的一个候选 KL 下降 30%，但 191 条长答中有 12 条截断，原模型仅 3 条。
3. **分开搜索与终测。** 论文的 agent 看不到参考轨迹或终测题；监督端冻结候选、记录任务并共享有期限的 GPU 队列。智能体用分域 KL 和自己的长生成抽查改配方，最终提交后才跑正式任务。这是[独立验证闭环](../methods/coding-agent-verification-loops.md)在量化上的实例。

```mermaid
flowchart TD
    A["原模型、目标精度、服务内核、搜索预算"] --> B["Agent 提出配方及校准数据"]
    A --> R["隔离评估端缓存原模型轨迹和 top-128 分布"]
    B --> C["GPU 调度器执行 PTQ 构建"]
    C --> D["冻结候选并用目标服务内核测 KL"]
    R --> D
    D -->|每轮评分反馈| B
    D -->|少量候选| E["用独立自选题检查长答循环与截断"]
    E -->|更新判据和配方| B
    D --> F["到预算上限前提交选定权重"]
    E --> F
    F --> G["独立终测并用标准格式部署"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant U as 调用者
    participant C as qda_agent CLI 和 flow
    participant A as 编码智能体
    participant J as JudgeHost 和 GPU 队列
    participant Q as qda_quant CLI
    participant K as qda_kl 和服务引擎
    U->>C: qda-agent prepare
    C->>K: qda-kl ref 生成参考缓存
    C->>Q: 构建 candidate 0
    C-->>U: 写入 search.yaml
    U->>C: qda-agent search
    C->>C: 调用 doctor 并进入 run
    C->>A: 启动搜索回合
    loop 在资源预算内
        A->>J: 提交 qda build 配方
        J->>Q: 执行 BuildConfig.build
        Q-->>J: 标准格式 checkpoint
        A->>J: 请求 kl
        J->>K: 从冻结副本读取，排队执行 score
        K-->>J: 汇总 KL
        J-->>A: 可查询分数
        opt 长答复核
            A->>J: 请求 gencheck
            J->>K: 运行长生成检查
            J-->>A: 检查结果
        end
    end
    A->>J: handin 提交排序候选
    J-->>U: 写出胜出结果与报告
    U->>K: qda eval RUN_DIR 对照 candidate 0 的留出 KL
```

调用链对照[固定版本源码](../../sources/repos/humanfia-qda.md)；时序图末尾是公开 quickstart 的留出检查，不是论文各任务套件的完整终测。

## 论文评测

- **主表：** Qwen3.5-9B 和 Qwen3.8-27B（线性注意力混合、稠密 MLP）、Qwen3.6-35B-A3B（混合注意力 MoE）和 DeepSeek-R1-Distill-Llama-8B（全注意力稠密）。各模型以同精度最强公开配方为对照，W4A16、W4A8、W3A16 平均领先 **0.9、1.4、2.2 个百分点**；是 12 组里的 11 组领先，不是全胜。例外是 Qwen3.6-35B-A3B W3A16 比 GSQ 低 0.2 点。每组搜索使用 64 GPU 小时。
- **GLM-5.3-Flash：** 一次搜索约 **6.5 小时，16 张 GB300**，按卡数乘墙钟约 104 GPU 小时预留量；**69 美元只计智能体 token**。表 3 的四项是数学、GPQA-Diamond、LiveCodeBench v6 和 SuperGPQA；终测统一用 4 张 GB300、vLLM 0.31、TP4 和相同抽样设置。

| GLM-5.3-Flash 权重 | 四项平均准确率 | FP8 相对保留率 |
|---|---:|---:|
| 原 FP8 | 77.7% | 100% |
| QDA NVFP4 | 76.4% | 98.3% |
| NVIDIA NVFP4 | 75.3% | 96.9% |
| Red Hat AI NVFP4 | 74.8% | 96.3% |

同一表里 QDA 在四项中的三项领先；GPQA-Diamond 比 Red Hat AI 低约 0.1 点。论文中 QDA checkpoint 为 183.6 GiB，这不是含 KV 缓存、工作区或并发请求的峰值显存。

## 结论

QDA 说明离线配方搜索能在不加在线算子的条件下提高部分模型的量化质量，但最终应按目标任务与服务栈验收。

1. **锁目标格式与内核**，再测校准、舍入和尺度调优的组合；不要直接迁移旧模型的最佳设置。
2. **用 KL 排序，用长生成否决失稳候选**；同时保留分域成绩、循环和截断率，最后用封存任务评分。
3. **拆开预算**：报告 GPU 型号、卡数、墙钟、搜索 token 成本与最终评测成本，不把搜索成本算作推理开销。
4. **复测服务表现**：逐项记录任务精度、峰值显存、首 token 与尾延迟和解码吞吐；机器人上层再用实际任务回放验证，不以语言题分数替代动作成功率。
5. **确认发布范围**：可下载权重、可运行公开工具与能重建论文特定 checkpoint 是三个不同层次。

## 与其他工作对比

| 对照 | 关键差别和证据 |
|---|---|
| GPTQ、AWQ、GSQ | 常作为单独基线，也能作为配方零件；QDA 搜组合、数据和尺度，不是用 Agent 取代量化算术。 |
| NVIDIA ModelOpt recipe search | 论文表 4 在同一 agent、Qwen3.6-35B-A3B 和 64 GPU 小时下，QDA 高 0.5–1.3 点。该比较同时更换方法库、评估和调度，不能把差值归因于单一模块。 |
| ParoQuant | 需要在线输入旋转。论文附录 D 在 Qwen3.8-27B W4A16 的单 GH200 解码测试，QDA 与 GPTQ 吞吐差在 0.2% 内，较 ParoQuant 快 1.30–1.75 倍；不是 GLM NVFP4 的延迟测量。 |
| [MACaQ](./paper-macaq.md) | MACaQ 关注 MXFP4 的量化校准算法；QDA 是跨配方搜索系统，GLM 案例为 NVFP4。两种 FP4 格式及其内核不能互换。 |

## 工程实践

- 已核对 [Apache-2.0 代码](https://github.com/humanfia/qda)、[作者项目页](https://mit-han-lab.github.io/qda-blog/)与[GLM 权重卡](https://huggingface.co/qda-lab/QDA-GLM-5.3-Flash-W4A4)。GLM 卡的量化范围为 routed experts 和若干稠密 MLP；MTP 专家为 FP8，注意力、共享专家和部分其他模块保留 BF16。权重卡示例用 Blackwell、CUDA 13.0 和 TP4。不要默认每个公开权重都能用同一版本 SGLang 或 llama.cpp 加载。
- 从[公开小模型构建](../../sources/repos/humanfia-qda.md)出发更容易区分初始化和量化问题。独立评测不提供给搜索 agent；公开实现搜索默认隔离为 `none`，不要在共享主机或含私密凭据的账户直接跑默认搜索。
- 结合[模型推理与服务部署](../methods/ai-model-serving-inference.md)核对低比特算子、上下文、并发和回退路径。本次仅核读源码与文档，没有启动 GPU 搜索或复跑服务器基准。

## 局限与风险

- KL 比较同一固定前缀下的分布，不保证模型沿自己的轨迹保持正确；若校准分布、推理内核或用例变化，分域排序需再验证。
- “零额外开销”是相对同精度标准服务路径没有引入额外在线算子，不代表相对 FP8 的请求延迟、显存或所有后端吞吐已有统一结论。
- GLM 只有一次论文搜索。已发布 checkpoint 不等于其精确构建配方已开放；论文新增模型还用到特定架构适配和 FP8/MTP 支持。

## 关联页面

- [AI 模型压缩与推理优化](../methods/ai-model-compression.md)
- [Coding Agent 验证闭环](../methods/coding-agent-verification-loops.md)
- [模型架构纵深 Stage 5：规模、效率与部署](../../roadmap/depth-model-architecture.md)

## 参考来源

- [QDA 论文 v1 全文核读](../../sources/papers/qda-arxiv-2611-23388.md)
- [MIT HAN Lab 项目页及资源](../../sources/sites/qda-han-lab.md)
- [QDA 仓库与运行入口](../../sources/repos/humanfia-qda.md)

## 推荐继续阅读

- [官方搜索与预算文档](https://github.com/humanfia/qda/blob/dc39a02bfd87bb2790e34001708d54ce9131e076/docs/search.md)
- [NVIDIA Model Optimizer](https://github.com/NVIDIA/Model-Optimizer)
