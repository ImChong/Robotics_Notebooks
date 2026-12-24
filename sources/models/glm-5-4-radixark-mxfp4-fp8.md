# RadixArk GLM-5.4-MXFP4-FP8 量化权重

- **模型：** <https://huggingface.co/RadixArk/GLM-5.4-MXFP4-FP8>
- **发布方：** RadixArk（第三方量化，不是 Z.ai 官方原版）
- **声明上游：** <https://huggingface.co/zai-org/GLM-5.4>
- **固定版本：** [80eececd1e19a4531c499fe89a60e971853b3ecb](https://huggingface.co/RadixArk/GLM-5.4-MXFP4-FP8/tree/80eececd1e19a4531c499fe89a60e971853b3ecb)，2026-12-23 10:20 UTC 发布模型卡；API 列出 142 safetensors 分片、没有单独 LICENSE 或转换脚本。
- **核对范围：** 通读固定 README 及完整 config.json/chat_template.jinja，读取 API 文件名与提交历史；配置 SHA256 与模型卡一致，模板 SHA256 与模型卡一致但和当前官方 checkpoint 不同。核对官方 SGLang 部署文档中该变体的实际入口与硬件验证条件；未下载/逐一检查 142 分片，没有复现模型性能。
- **通读：** 已完成

## 量化契约与来源差异

- routed experts 使用 MXFP4 E2M1 + 32 元素块 UE8M0 scale；非路由线性层使用每输出通道 E4M3 FP8 与 FP32 scale。模型卡称 76 个 MoE 层（75 主干 + 1 MTP）共 58368 路由专家线性投影，676 非路由线性投影，892 高精度 tensor 保留。
- [固定 config](https://huggingface.co/RadixArk/GLM-5.4-MXFP4-FP8/raw/80eececd1e19a4531c499fe89a60e971853b3ecb/config.json) SHA256 ccfdf626d3e5b09842af8971cf79cfdbd5459bb9fb6868e93e53f7ff6edb2f9d；实际解析 quant_method=mxfp4、fp8_channelwise_layers=676 项、ignore=669 项。模型卡的 [template](https://huggingface.co/RadixArk/GLM-5.4-MXFP4-FP8/raw/80eececd1e19a4531c499fe89a60e971853b3ecb/chat_template.jinja) SHA256 46b2e2137e2759355b3e0e3e90cf4bd172b568437a75588af5c457cc8c095b2e，与当前官方模板 2614a3c… 不同。
- 作者称磁盘 384.18 GiB，源 Block-128 FP8 704.99 GiB，减少 45.5%；当前 Z.ai 同名主 checkpoint 实际 MXFP8 [1,32]，SGLang 文档另外列出 GLM-5.4-FP8（Block-128，约 705 GiB，该模型 API 本次 401）。作者没有给源 checkpoint 的精确提交号，不能宣称是当前官方 MXFP8 的逐字节一致派生，或把权重大小等同推理峰值显存。
- 模型卡称沿用 MIT，上游已核实的两个公开版本是 GLM-5.4 自定义许可（当前 10 亿美元条件，初始 100 亿美元）；衍生仓没有许可证文件，不以第三方描述覆盖官方授权文本。

## 作者报告的评测（SGLang，不是本次复现）

- GSM8K 200 题 197/200→198/200；全 1319 题变体 1285/1319，原版没给全量对照；HumanEval 162/164 两者一致；MMLU-Pro 200 题 182→184；AIME 2025 29/30→30/30。
- MMMU 60 题中源模型完成子集 46/50（全样本 46/60），变体 41/44 或 38/40；分母与完成情况不同，不能只用子集百分比论证精度提高。
- 16K–512K 五个独立 prefix NIAH 双方通过；1M 独立 prefix 964K–984K 用 FP8 KV，通过找针不等于长程复杂任务无误。原版/变体结果非逐 token 等价性证据。
- SGLang cookbook 的 M890 配方包含单机 MXFP4-FP8 DEP8，作者报告相同 97.42% GSM8K 与 AIME 30/30，属发布方案一手资料，未证明与第三方模型卡是独立重复试验。服务入口 python3 -m sglang.launch_server；上游源码主分支未核实此型号的完整算子执行路径。

## 对 wiki 的映射

- [GLM-5.4 变体小节](../../wiki/entities/glm-5-4.md#第三方量化-radixark-mxfp4-fp8)
