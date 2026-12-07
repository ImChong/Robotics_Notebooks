# InternLM/Sage-Interaction 官方实现与权重

- **固定代码版：** [faa3832](https://github.com/InternLM/Sage-Interaction/tree/faa38320305479696155fbbc883012567d638c68)；官方 README 标注代码与 9B 权重均为 Apache-2.0。
- **项目入口：** [官方项目页](https://internlm.github.io/Sage-Interaction/) · [Hugging Face 模型卡](https://huggingface.co/internlm/Sage-Interaction) · [ModelScope](https://modelscope.cn/models/Shanghai_AI_Laboratory/Sage-Interaction)。
- **权重抽查：** [Hugging Face 固定版本](https://huggingface.co/internlm/Sage-Interaction/tree/f9c82a44ed3ed773daf2bfe042eac320029649ed) 的仓库未设访问门槛，文件清单含四片 safetensors、处理器及语音解码资产。
- **仓库范围：** 公开 `demo/` 的前台语音运行链、WebSocket 网关和兼容 OpenAI API 的后台，以及 `sft/` 的监督微调入口。SFT 指南要求自备 JSONL 数据；不能据此推断论文的完整训练语料和评测工件已发布。
- **源码定位：** `demo/start_demo.sh`／`demo/launch.py` 启动；`gateway.py` 转发 WebSocket；`inference.py` 创建异步委派任务；`protocol.py` 整理查询和工具事件；结果进入投递队列并回填双工上下文。
- **环境与验证：** Linux、支持 BF16 的 NVIDIA GPU、Python 3.12、CUDA 12.8。2026-12-07 静态核对实现和发布入口；未下载大权重、未接入后台服务或运行 GPU 演示。
