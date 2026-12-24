# GLM-5.4 官方 API 与推理后端部署文档

- **Z.ai：** <https://docs.z.ai/guides/llm/glm-5.4>
- **SGLang 官方 cookbook：** <https://cookbook.sglang.io/autoregressive/GLM/GLM-5.4> · [全文 Markdown](https://docs.sglang.io/cookbook/autoregressive/GLM/GLM-5.4.md)
- **vLLM 官方 recipe：** <https://recipes.vllm.ai/zai-org/GLM-5.4>
- **核对日期：** 2026-12-24
- **核对范围：** 通读 Z.ai API 及关键技术段落、SGLang 部署文档的支持矩阵/配置与高级用法、vLLM 365 行部署配方与各架构适用条件；仅阅读文档和运行入口，没有运行集群或下载模型。
- **通读：** 已完成

## 重点口径

- 官方 GLM-5.4 API 模型 ID 为 glm-5.4，输入视频/图像/文本/文件，输出文本；thinking 仅 enabled，明确推理预算 low/high/max，默认 max；文档建议 temperature 1、top_p 0.95、clear_thinking false。
- 循环模型继续预训练引入权重共享，中段两遍，门控改变 update 幅度非动态跳过。第二轮用首轮全局稀疏索引和 KV，再叠加自身 128-token 滑窗；复杂任务并不保证延迟更短。
- SGLang 文档声明 81 种配置中 58 verified、23 unverified，仅对各个明确硬件与 checkpoint 有效。B300、GB300、H200、TPU7x 及真武 M890 给出特定测试；部分其他硬件只列支持配置，真武 810E INT8 使用 dummy 权重仅验证服务启动。SGLang 对 M890 指定 MXFP4+通道 FP8，不把该配方直接等同 RTX GPU 路径。
- vLLM recipe 说明使用 GLM-5.4 特制容器/未发布 nightly 支持，GB300 单托盘 TP4 配置 FlashInfer sparse MLA 和 nvfp4_ds_mla KV；AMD MI350X/355X 配方用 AITER/FP8 KV，Ascend 路线实验性且配置/存储限制独立。该 NVFP4 KV 格式不是权重格式。
- vLLM 给出约 754B 总量和 32B active/token；SGLang 以 744B target、754B 含 MTP、42B 物理、56B expanded compute-equivalent 表达；厂商家族表 744B-A40B。因此保留各原文口径，未重数参数。
- 官方文档的最高 200 tokens/s 与高峰 70–80 tokens/s 是在线服务报告，不是硬件关节控制频率。复现应记录端到端 TTFT、TPOT、并发、上下文、硬件和 checkpoint 版本。
- 具体模型运行源码：官方系列仓库含 README/资产/示例，HF 模型仓仅参数及配置、模板；官方链接的 Transformers `glm_loop` 文档及主分支建模文件此次 404，SGLang/VLLM 主分支未核实对应完整执行链；运行时配方不能冒充内部源码审计。

## 对 wiki 的映射

- [GLM-5.4 独立实体](../../wiki/entities/glm-5-4.md)
