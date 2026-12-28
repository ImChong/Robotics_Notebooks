# WildTrack3D 权重

- **类型：** model
- **原文：** https://huggingface.co/weikaih/WildTrack3D
- **固定版本：** f412dc88b25d02908abde0646701efd5807714b1
- **许可：** SAM License，公开非gated。
- **核对范围：** 2026-12-28 HF API及固定版本模型卡、文件名和阶段表；未下载checkpoint或运行推理。
- **通读：** 已完成
- **对应节点：** [WildTrack3D](../../wiki/entities/paper-wildtrack3d.md)

API列model.ckpt、三个stages文件（model 5.13GB，video 5.13GB，image 4.80GB，head init 3.74GB，体积取自模型卡）。文件只有模型权重。公开最终模型为8轮视频再16帧长上下文训练1轮，论文4轮；模型卡指标仍是论文表，当前源码README另列发布模型。部署应按实际配置/版本。
