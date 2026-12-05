# VelvetVoice 官方代码与技术文档

- **原文：** [Yatharth Sharma / VelvetVoice](https://github.com/ysharma3501/VelvetVoice/tree/5207936520146cd2501cfb238fc994652a57f8fc)
- **类型：** 官方推理项目，非论文条目
- **核对日期：** 2026-12-05
- **核对范围：** 固定提交的 README、advanced_usage、character_creation、LICENSE、Python 加载与推理入口、语音库及文本归一化实现、发布测速脚本与 performance.json。
- **通读：** 已完成
- **许可：** GitHub 代码 Apache-2.0；模型另见 [权重与模型卡](../models/velvetvoice.md)。
- **在线项目入口：** [官方 Space](https://huggingface.co/spaces/YatharthS/VelvetVoice)、[作者发布帖](https://x.com/Yatharth3501/status/2127516063969452245)。

## 原文要点

- 发布了 CPU/CUDA 推理与分块输出。TTS 使用 Pocket-TTS 兼容配置和一步流匹配潜变量采样；一步发生在每次潜变量生成中，不代表整句话只调用一次网络。
- Python 高层入口把音色检索、语音合成、文本归一化分离。描述生成音色时先从参考库检索，再按需编辑嵌入及音频，输出参考 WAV；从已有声音克隆则以已授权录音为条件。
- [测速记录](https://github.com/ysharma3501/VelvetVoice/blob/5207936520146cd2501cfb238fc994652a57f8fc/tests/performance.json) 对应 [低层基准脚本](https://github.com/ysharma3501/VelvetVoice/blob/5207936520146cd2501cfb238fc994652a57f8fc/tests/benchmark_release.py)：热身后取三次中位数，固定文本，18M 测试配置与预设音色。GPU 峰值来自 32 条合并吞吐，不能用于推断单请求首包。CPU 型号未在报告中列出。
- 公开仓库提供推理、导出和跑分代码，未见完整训练数据与从头训练配方。未找到独立论文或正式技术报告。
