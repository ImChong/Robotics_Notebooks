# Ling-3.3-flash：官方模型卡、权重与架构代码

- **模型卡 / 权重：** https://huggingface.co/inclusionAI/Ling-3.3-flash
- **模型仓库：** [固定提交 dc830a57e4d00d675978946b7a48f33115a6af6c](https://huggingface.co/inclusionAI/Ling-3.3-flash/tree/dc830a57e4d00d675978946b7a48f33115a6af6c)
- **发布方：** InclusionAI；训练内容摘要标注 Ant Intelligence (Hang Zhou) Technology Co., Ltd，2026-12-25。
- **许可：** Hugging Face 模型卡 MIT。第三方模型、框架、数据许可独立核查。
- **核对范围：** 固定版 README 全部正文、两张原始评测图、Hub API 文件元数据、config/generation_config、模板、模型/processor关键前向及路由源码；2026-12-25 TDS v1.0 的6页全文；SGLang模型部署说明核对主要硬件配方。未下载全部权重或执行远端模型代码，也未核对所有关联框架实现。
- **通读：** 已完成

## 权重和架构

Hub API 非私有、非 gated。53个 safetensors 分片均含LFS大小和 SHA256 元数据，合计566,681,940,319 B（566.68GB / 527.76GiB），不含配置及缓存等额外文件。Hub safetensors 统计564,465,283,888 个元素（562,414,485,504 FP8 E4M3，2,050,243,440 BF16，554,944 F32，含量化相关张量），与模型卡约560B/25B active 属不同口径。config: 72层、63 KDA +9 CSA（layer_group_size 数组复算）、4层 dense、512路由专家/1共享/每 token 8路由专家，hidden4096，64 attention heads，expert1280、dense10240，index heads32、压缩4、topK2048 token（代码 budget 512压缩组）、最大位置1048576，vocab157184。`quantization_config` FP8 E4M3、动态 activation、block量化。激活25B不是存储需求；即使粗略平均4卡仍需约131.94GiB每卡静态文件量，不含KV cache、运行时和显存分配。

## 源码与推理

- [config](https://huggingface.co/inclusionAI/Ling-3.3-flash/blob/dc830a57e4d00d675978946b7a48f33115a6af6c/config.json)、[modeling](https://huggingface.co/inclusionAI/Ling-3.3-flash/blob/dc830a57e4d00d675978946b7a48f33115a6af6c/modeling_bailing_moe_v3_3.py)、[processor](https://huggingface.co/inclusionAI/Ling-3.3-flash/blob/dc830a57e4d00d675978946b7a48f33115a6af6c/processing_bailingmm2.py)：BailingMM2Processor 生成文本/视觉输入；`BailingMoeV3VLForConditionalGeneration.forward` 调 `BailingMoeV3VLModel.forward`，视觉 features 通过 projector 后与文本占位符尺寸核验及 masked_scatter，算3D位置，调用基础 decoder；KDA/MLA+CSA依据层类型切换，前4层 dense，余层 sigmoid gate 路由8专家，FP32打分、分组选择再用未加bias概率归一缩放，与共享专家合成；lm_head 输出 token logits，past_key_values缓存返回。公开参考 CSA 实现注释短序列，不能把它的性能等同生产 kernel。
- [SGLang Cookbook](https://docs.sglang.io/cookbook/autoregressive/InclusionAI/Ling-3.3-flash) / 模型卡：`sglang.launch_server` 8×H200/B200 TP8、4×GB300 TP4（指定 `--bf16-gemm-backend torch`）；匹配版本容器，可选 DSpark 独立 draft checkpoint，5 speculative tokens、block size4。SGLang cookbook 给出 GB300四卡 1024输入token、单请求的输出124.9→201.7 token/s，非端到端机器人控制时延。vLLM serve 支持相应版本、TP配置与expert parallel；生产实现另有优化。推荐 temperature1.0/top_p0.95/top_k20；默认 thinking 开启；OpenAI兼容 chat API 文本/图像/视频输入、文本输出。trust-remote-code 需要审查，不应盲运行。官方训练源代码及训练数据未公开确认。
- 本次只运行 Python 配置/元数据6个断言与3个源文件的 AST 语法解析，均通过；未运行 GPU 推理、任何模型代码或完整checkpoint下载。

## 作者评测

模型卡及两张图：AA Intelligence Index v5.1.1 30→41、Terminal-Bench-Science 19.1→39.0、HLE-Diamond18.5→37.1、AutomationBench64.4→78.7、GDP.pdf24.8→38.0、AA-Omniscience准确率31.8→34.0、幻觉34.7→20.8（相对减少40.1%）。图示 Terminal-Bench4.1 61.1、DeepSWE74.3、FrontierCode23.9、SkillsBench78.2、Toolathlon77.2、BrowseComp93.0、MMMU-Pro81.6、BabyVision92.0、ZeroBench58.0。各指标不同且不代表普遍领先；SkillsBench改32/87、Toolathlon改28/108，BrowseComp使用搜索API和200k压缩阈值，比较必须统一 harness、工具权限与预算。均为模型卡作者报告，未复跑。

## 训练数据披露

[公开训练内容摘要](https://huggingface.co/inclusionAI/AI-Transparency/blob/main/Ling-3.3-flash_TDS-Summary.pdf) v1.0，更新2026-12-25，6页。文本>10万亿tokens、图像100万–10亿、视频1万–100万小时（范围估计，不是精确训练量）；数据截止约2026-07。自述涵盖公开来源（Common Crawl等）、授权数据、自爬取、Ling 3.0系列生成的合成文本；表中否认使用用户与模型/其他服务交互数据。包含数据筛选和权利保留处理描述，不是完整可下载数据或独立合规审计。模型输出文本，不是 VLA/机器人控制器。

- [Ling-3.3-flash 实体](../../wiki/entities/ling-3-3-flash.md)
