# Kimodo Qwen Adapter · 社区文本编码器与 GLB 动画工具

- **类型：** repo / model
- **维护者：** GitHub 用户 ubaada；本工具不是 NVIDIA 官方 Kimodo 更新。
- **仓库：** https://github.com/ubaada/kimodo-qwen-adapter
- **固定代码版本：** [9d78389a1478e1e622adf80adf9448e449cb5973](https://github.com/ubaada/kimodo-qwen-adapter/tree/9d78389a1478e1e622adf80adf9448e449cb5973)
- **模型卡：** https://huggingface.co/ubaada/kimodo-qwen3-0.6b-adapter
- **权重配置：** https://huggingface.co/ubaada/kimodo-qwen3-0.6b-adapter/blob/main/config.json
- **演示入口：** https://huggingface.co/spaces/ubaada/kimodo-qwen-demo
- **上游：** https://github.com/nv-tlabs/kimodo / https://huggingface.co/nvidia/Kimodo-SOMA-RP-v1.2
- **核对日期：** 2026-12-22
- **核对范围：** 阅读作者仓库 README 全文、requirements、两个核心 Python 文件（encoder、GLB），数据准备、教师编码、训练和基准 4 个 Python 文件、量化网格 SVG、HF 模型卡全文及 config.json。未下载/执行模型权重，未复跑作者 GPU 基准或浏览器 3D 演示。
- **通读：** 已完成
- **许可：** 作者 README 和 HF 模型卡声明 Apache-2.0；GitHub 根目录未见独立 LICENSE。上游权重、教师与数据的独立许可不能自动继承。

## 固定阅读索引

| 源文件 | 内容摘要 |
| --- | --- |
| [README](https://github.com/ubaada/kimodo-qwen-adapter/blob/9d78389a1478e1e622adf80adf9448e449cb5973/README.md) | 安装、generate/bake/animate、64 prompts 检索指标、量化对比和训练命令 |
| [kimodo_qwen_encoder.py](https://github.com/ubaada/kimodo-qwen-adapter/blob/9d78389a1478e1e622adf80adf9448e449cb5973/kimodo_qwen_encoder.py) | 1024→4096 projector、末 token pooling、长度列表、空文本零向量、PEFT 加载及 bnb 量化 |
| [kimodo_glb.py](https://github.com/ubaada/kimodo-qwen-adapter/blob/9d78389a1478e1e622adf80adf9448e449cb5973/kimodo_glb.py) | 固定 SOMA77 的 NPZ 生成、已有 skeleton 的骨骼匹配、GLB root translation/rotation tracks |
| [prepare_data.py](https://github.com/ubaada/kimodo-qwen-adapter/blob/9d78389a1478e1e622adf80adf9448e449cb5973/train/prepare_data.py) | 文本收集去重、验证划分、抽取两个固定运动投影层 |
| [precompute_teacher.py](https://github.com/ubaada/kimodo-qwen-adapter/blob/9d78389a1478e1e622adf80adf9448e449cb5973/train/precompute_teacher.py) | 双向 Llama 教师与精确长度分桶，生成 4096 维教师嵌入 |
| [train.py](https://github.com/ubaada/kimodo-qwen-adapter/blob/9d78389a1478e1e622adf80adf9448e449cb5973/train/train.py) | MLP warmup、rank32 LoRA 联训、运动层投影监督，导出 adapter.safetensors 与 config |
| [evaluate.py](https://github.com/ubaada/kimodo-qwen-adapter/blob/9d78389a1478e1e622adf80adf9448e449cb5973/train/evaluate.py) | 120 frames/50 步的成对动作与 TMR 检索；load 后的 CUDA 当前已分配量，并非峰值 |
| [quant_grid.svg](https://github.com/ubaada/kimodo-qwen-adapter/blob/9d78389a1478e1e622adf80adf9448e449cb5973/assets/quant_grid.svg) | 单独 32 个复杂文本、300 frames、相同种子下的 4×4 量化对照；Q4+Q4 为 0.85 GB、TMR 0.7796、R@1 68.8% |

## 关键边界

显存数字与 TMR 检索均为作者条件下报告。64 prompt 主基准与 32 prompt 量化对照互不混用。作者提供可读训练和推理源码，但未发现逐次量化扫表执行日志；GLB 需要预绑定骨架，非真实机器人物理控制。67 MB adapter 仍需独立 Qwen 基础模型及 Kimodo 权重。

## 对应 Wiki

- [Kimodo Qwen Adapter](../../wiki/entities/kimodo-qwen-adapter.md)
- [Kimodo](../../wiki/entities/kimodo.md)

HF API 核对：模型公开、未加 gate；2026-12-18 版本 `96a6b9eb31a396d2c3600e874cada0a82a0ea94d` 列出 adapter.safetensors、config.json、两个图表及模型卡；演示 Space README 声明静态页面精度对照，未将其认作实时 GPU 推理服务。
