---
type: entity
project_id: zai-glm-5-4
tags: [foundation-model, multimodal, llm, moe, transformer, recurrent-depth, inference]
status: complete
updated: 2026-12-24
project: https://z.ai/blog/glm-5.4
docs: https://docs.z.ai/guides/llm/glm-5.4
weights: https://huggingface.co/zai-org/GLM-5.4
original:
  - ../../sources/sites/zai-glm-5-4-loop-transformer.md
  - ../../sources/models/glm-5-4-model-card.md
  - ../../sources/models/glm-5-4-radixark-mxfp4-fp8.md
  - ../../sources/sites/glm-5-4-serving-docs.md
sources:
  - ../../sources/sites/zai-glm-5-4-loop-transformer.md
  - ../../sources/models/glm-5-4-model-card.md
  - ../../sources/models/glm-5-4-radixark-mxfp4-fp8.md
  - ../../sources/sites/glm-5-4-serving-docs.md
  - ../../sources/repos/zai-glm-5-family.md
related:
  - ../concepts/general-looped-models.md
  - ./article-visual-looped-transformers.md
  - ../methods/ai-model-compression.md
  - ../methods/ai-model-serving-inference.md
  - ./inkling-2-mini.md
  - ../concepts/llm-inference-vram-estimation.md
summary: "智谱 GLM-5.4 是开放权重图文视频 MoE 循环 Transformer；78 个物理解码层，中间 28 层执行两遍，主干共 106 次层应用；官方模型和 RadixArk 混合量化变体须分开核验。"
---

# GLM-5.4：循环 Transformer、多模态编码与模型服务

## 一句话定义

通过对已预训练 GLM-5 边界内的 28 个中间层做两次共享参数计算，配合门控残差更新、分层 KV 缓存和稀疏专家，使模型在不增加这组层的静态权重时扩展每 token 的计算深度。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| MoE | Mixture of Experts | 稀疏专家网络 |
| MLA | Multi-head Latent Attention | 压缩历史键值注意力 |
| DSA | DeepSeek Sparse Attention | 索引选择稀疏历史位置 |
| KV | Key–Value | 历史注意力缓存 |
| MTP | Multi-Token Prediction | 预测额外 token 的草稿模块 |
| SWA | Sliding Window Attention | 第二轮自己维护局部缓存 |
| MXFP4 | Microscaling Floating Point 4-bit | 第三方变体的路由专家权重格式 |
| MXFP8 | Microscaling Floating Point 8-bit | 主官方 checkpoint 配置中的权重格式 |

## 为什么重要

在长流程机器人任务中，高层智能体需要维持上下文、规划和工具状态。GLM-5.4 代表额外计算沿网络深度而非仅沿文本 token 数量增长的路线。计算深度、权重显存、KV 缓存、延迟与输出质量须分别测量。它是文本生成及工具调用模型，不是经验证的 VLA 或关节控制器。

## 核心信息

| 项 | 核验内容 |
|---|---|
| 开发方 | 智谱（Z.ai） |
| 权重 | [官方 HF 模型](https://huggingface.co/zai-org/GLM-5.4) 公共文件清单，2026-12-23 初次公开提交、当日更新许可；固定版本见下方 |
| 输入与输出 | 官方 API：文本、图像、视频、文件输入；文本输出；工具调用由宿主解析并执行 |
| 参数口径 | 家族仓库 744B-A40B；HF 计 754B；vLLM 文档约 754B（含视觉和 MTP）、32B active/token；SGLang 文档约 744B target、754B 含 MTP、42B 物理 active、56B expanded compute-equivalent active。原文统计边界不同，未独立重数 |
| 文本主干 | 78 物理层 = 26 prelude + 28 loop + 24 coda；26 + 28×2 +24 = 106 主干层应用另加 1 层 MTP 草稿模块 |
| 隐状态/专家 | 宽 6144、64 注意力头、首3层 dense、其余 75 层 256 routed experts 取8 + 1 shared expert |
| 上下文 | 1,048,576 tokens (config)，API 最大输出 128K |
| 权重格式 | 官方 pinned config: MXFP8，scale UE8M0，block [1,32]；142 分片的 RadixArk 变体是独立下载 |
| 许可 | 当前 HF 自定义 GLM-5.4 License，非 MIT；第三方量化声明有冲突，详见局限 |

## 核心原理

1. **继续训练后引入循环**：由现成基座改造，不从头训练共享层。26 前置层处理一次，中间 28 层计算第一轮状态，经逐 token 门控比例写回，再使用同组权重改进第二轮表示，最后 24 层读出。两个循环不同门控；目前轮数固定，不是早退控制。
2. **混合缓存**：首轮建立全上下文稀疏 KV 和 TopK=2048 索引；第二轮重用前轮的索引与全局选中的 KV，并另外保存自己 128 token 的局部缓存。允许相同位置同时读两轮表征；增加一轮不需要完整复制百万 token KV，但还要执行额外层及注意力。
3. **视觉与文本接口**：24 层视觉塔（宽 1024、输出宽 6144、patch 14）编码输入图像和视频。公开 processor_config 的视频 fps=2 是输入配置；实际输入采样、视觉预处理和模型服务延迟另测。文本与视觉标记、工具描述/回执经过实际 chat_template.jinja 构造输入。
4. **生成**：主干反复自回归产出 token，可用 checkpoint 内置 MTP 草稿预测进一步提高接受长度；输出文本由服务端解析为 reasoning、普通文本与结构化 tool calls。宿主负责授权、调用或拒绝外部工具。

## 流程总览

```mermaid
flowchart TD
 I["文字、图像、视频及任务历史"] --> P["视觉处理器与聊天模板"]
 P --> E["视觉及文本 embedding"]
 E --> A["Prelude：26 层"]
 A --> B["共享中段：28 层 第一轮"]
 B --> G["逐 token 门控残差写回"]
 B --> K["首轮全上下文稀疏 KV + DSA 索引"]
 G --> C["同一中段：28 层 第二轮"]
 K --> C
 C --> S["第二轮独立 128-token 局部 KV"]
 S --> C
 C --> D["Coda：24 层"]
 D --> T["文本 token / MTP 草稿"]
 T --> H["服务端解析输出"]
 H --> U["宿主选择是否调用工具"]
 U --> P
```

依据官方开发文档、配置及 SGLang/vLLM 运行指南。图中的 P 是公开的输入组装接口，不把视觉与文本分支画成等价单一 token 操作；循环增加的执行次数与主干存储的层数分开统计。

## 源码运行时序图

完整 GLM-5.4 GPU/NPU 算子链的实际源码暂未核实；官方 HF 公开的 `chat_template.jinja` 可阅读，故仅绘制**已核实的输入序列化边界**，不冒充训练/推理内核源码。

```mermaid
sequenceDiagram
    participant U as API宿主
    participant J as chat_template.jinja
    participant R as visible_text
    participant T as render_tool_response
    participant M as 序列化输入
    U->>J: messages / tools / reasoning_effort
    J->>J: effective_reasoning_effort 回退 max
    loop 消息遍历
        alt user / assistant
            J->>R: content
            R-->>J: 文本或多模态特殊标记
        else tool
            J->>T: tool回执
            T-->>J: 对应回执标记与内容
        end
    end
    J->>M: 序列及生成提示
    M-->>U: 待 tokenizer / backend 的字符串
```

源文件：[固定模板](https://huggingface.co/zai-org/GLM-5.4/raw/e123c583d8cea643b7fec941d9b4b925a4ca4c2b/chat_template.jinja)。模板从消息内容和历史工具结果生成字符串，不负责运行工具，不是视觉编码或注意力实现。两份 checkpoint 模板结构相似但哈希不同。CPU 端 Jinja2 3.1.6 安全沙箱的单条合成文本+图像占位 smoke 中，两份都产生指定 Low effort、图像标记及 assistant think 开始标记。此测试不加载权重、不访问图像 URL、不调用工具，也不证明两模板对所有输入等价。

## 实验与评测

- 官方开发文档的 **30B 同参数消融** 增加约10%训练计算，采用 200K 长上下文 SFT 后开启 thinking 模式；多数列举基准输出长度下降 10–14%，不是 750B 旗舰模型同硬件推理耗时。发布方认为推理任务收益更大，仍指出过长思考问题。
- 在线公布的最高 200 tokens/s（非高峰）、70–80 tokens/s（高峰）不是单卡或机器人控制频率，文档没有给统一并发与上下文条件，不作横比。
- SGLang cookbook 81 配方中标为 58 verified、23 not verified，覆盖不同 GPU/NPU/TPU、权重类型及评测。M890 变体结果见下面；部分配置用 dummy 权重仅证实服务能启动。
- 官方用于工程、CAD、视频和游戏生成的发布示例不是闭环机器人抓放、行走成功率或功能安全认证。

## 第三方量化 RadixArk MXFP4-FP8

[模型下载](https://huggingface.co/RadixArk/GLM-5.4-MXFP4-FP8)，第三方发布，和官方主模型是不同 checkpoint，保留同一架构实体、分开来源及部署证据。

| 子模块 | 变体格式（模型卡、配置） |
|---|---|
| 58,368 路由专家线性投影（76 MoE 层 ×256×3） | E2M1 4-bit 压缩 + UE8M0 每32元素 scale |
| 676 非路由线性投影（dense、MLA、indexer、shared experts） | 每输出通道 FP8 E4M3 + FP32 scale |
| 892 高精度 tensor（作者报告） | 视觉塔、词嵌入、norm、router/loop gate、lm_head 保留 BF16/FP32 |
| 文件规模 | 142 个 safetensors 分片；作者称 384.18 GiB 磁盘，较其描述的 704.99 GiB Block-128 FP8 源减 45.5% |

原始 HF 同名模型公开初始及当前 config 实际是 MXFP8（1×32 UE8M0），SGLang 文档另列 GLM-5.4-FP8（Block-128）约 705 GiB，但该链接 API 本次 401，第三方也未固定具体原始 revision；不把差额当成与当前官方 MXFP8 等条件实测。两公开版官方 chat template 的 SHA256 与变体的实际 SHA256 不一致；变体模型卡的“模板与源一致”不能套用于当前官方版本。

**作者报告的对照**：GSM8K 200 题从197/200到198/200；HumanEval 同为162/164；200 题 MMLU-Pro 182→184；AIME 2025 29/30→30/30；变体 1319 题 GSM8K 为1285/1319（未给源模型全量数）。MMMU 只在各自完成子集统计，分母不同；独立 prefix 1M NIAH 两者通过，需区分长上下文找针、真实任务效率及 token 等价性。

SGLang cookbook 的 M890 单节点 MXFP4-FP8 DEP8 对应完整 GSM8K 97.42% 和 AIME25 30/30；此为发布方运行指南证据，非本站复现、不声称在 RTX 3070 部署可行。384 GiB 为磁盘模型文件，不包含 KV、激活、临时 workspace 或通讯。

## 工程实践

- 在线 API 使用模型名 `glm-5.4`，明确 reasoning_effort: low/high/max（默认 max）、temperature=1、top_p=0.95。模板始终生成思考标记，不能把低 effort 等同关闭计算循环。
- [vLLM recipe](https://recipes.vllm.ai/zai-org/GLM-5.4) 指向特制镜像及尚未发布的版本；GB300 TP4 例使用 FlashInfer sparse MLA、NVFP4 KV（不是 NVFP4 权重）。[SGLang cookbook](https://cookbook.sglang.io/autoregressive/GLM/GLM-5.4) 依特定硬件区分 TP、DEP、PD 及不同格式 checkpoint。
- 变体模型卡的 SGLang 入口为 `python3 -m sglang.launch_server`，指定对应 checkpoint、TP8 与 EAGLE 3/1/4；其 M890 路线须对照 SGLang 官方版本、驱动及量化 kernel，避免直接复用不同硬件参数。第三方量化代码/权重来源与授权不清时先核实后部署。
- 机器人 SDK 中可将其用作语义规划、代码生成的候选，但动作必须经专用动作接口、授权、安全验证及实时控制层。以硬件实际 TTFT/TPOT/最大等待时限判定可用性，不拿文本吞吐替代端到端控制达标。

## 局限与风险

- **许可**：官方 HF 元数据为 other；[2026-12-23 15:32 UTC 更新的 LICENSE](https://huggingface.co/zai-org/GLM-5.4/raw/e123c583d8cea643b7fec941d9b4b925a4ca4c2b/LICENSE) 为 GLM-5.4 自定义许可。第 2 条规定运营 Model-as-a-Service 且关联方连续 12 个月累计总收入超过 10 亿美元时，商业使用软件或衍生作品前须经 Z.AI 安全审查；定义排除仅嵌入特定功能或单纯转发的服务。初始提交的阈值为 100 亿美元。第三方 RadixArk README 声称 MIT，但没有 LICENSE 文件，不能以该说明覆盖上游实际许可。具体业务应依据当前固定版本、产品定义及专业合规核查。
- 模型仓有权重、配置、tokenizer/processor、模板，未核实完整 GLM-5.4 专属训练与算子源码。系列仓的代码许可证和权重许可证分开；HF 机构发布的 X 原帖此次无法读取，不以转帖替代。官方研究博客本次正文抓取为空，但有此前通读归档与可核实的官方开发文档同主题内容。
- 复用权重不消除额外 FLOPs；门控更新强度不是按困难度改变轮数。1M 容量不同于每个工作负载在 1M 已验证稳定；独立 GPU/NPU 配方不应混用。未运行模型、未逐分片校验权重内容，未重新评测基准。

## 关联页面

- [General Looped Model](../concepts/general-looped-models.md)：时间、深度和生成步骤的区分。
- [视觉化循环 Transformer](./article-visual-looped-transformers.md)：跨模型缓存与门控机制。
- [Inkling 2 Mini](./inkling-2-mini.md)：中间层三次循环的不同体量模型。
- [模型压缩](../methods/ai-model-compression.md)：混合精度与对照实验。
- [模型部署](../methods/ai-model-serving-inference.md)：并发、队列、吞吐与尾延迟。
- [LLM 显存估计](../concepts/llm-inference-vram-estimation.md)：权重容量之外的 KV、激活与运行时开销。

## 参考来源

- [官方 HF 模型固定版本与许可核验](../../sources/models/glm-5-4-model-card.md)
- [官方技术博客原文归档](../../sources/sites/zai-glm-5-4-loop-transformer.md)
- [RadixArk 量化权重固定版本](../../sources/models/glm-5-4-radixark-mxfp4-fp8.md)
- [官方 API 与后端文档](../../sources/sites/glm-5-4-serving-docs.md)
- [官方 GLM-5 系列仓库核对](../../sources/repos/zai-glm-5-family.md)

## 推荐继续阅读

- [模型架构纵深路线](../../roadmap/depth-model-architecture.md)
- [官方模型](https://huggingface.co/zai-org/GLM-5.4) · [开发文档](https://docs.z.ai/guides/llm/glm-5.4)
- [家族技术报告 GLM-5](https://arxiv.org/abs/2602.15763)（并非 GLM-5.4 专属论文）
