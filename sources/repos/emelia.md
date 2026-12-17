# Emelia 部署源码、模型和参考动作

- **原文：** [官方仓库](https://github.com/Nangongyeee/Emelia) · [固定版本 1c64994](https://github.com/Nangongyeee/Emelia/tree/1c64994fdc2ae853c0e11ce2108719f4fc6ce6b9)。
- **核对范围：** README、部署指南、下载脚本、MuJoCo 主循环及 ONNX 调用，交叉核对 Hugging Face 文件清单。仅静态核对。
- **通读：** 已完成

根仓 MIT，包含 deploy 下的 sim2sim 和真机部署；未见完整 Isaac Gym 三轮训练代码。[模型和数据快照](https://huggingface.co/yeager1225/Emelia/tree/986a82b0d7466861a06ddd51f9da010df34ced57)列出 ONNX 与五个轨迹包，未下载或运行模型。独立 sim2sim 不需另启 SONIC，解码器已融合；真机交接另依赖 GEAR-SONIC 和动捕。
