# StereoViT: Stereo Vision Transformer for Robust Robot Manipulation

- **类型：** paper
- **作者：** Dingxi Zhang、Alexey Gavryushin、Bernt Schiele、Marc Pollefeys、Haofei Xu
- **机构：** ETH Zurich、Max Planck Institute for Informatics / Saarland Informatics Campus、Microsoft、KE:SAI
- **原文：** [arXiv:2612.07985v1](https://arxiv.org/abs/2612.07985v1) · [HTML](https://arxiv.org/html/2612.07985v1) · [PDF](https://arxiv.org/pdf/2612.07985v1)
- **发布日期：** 2026-12-04（v1）
- **项目：** [官方网站](https://kristen-z.github.io/projects/stereovit/) · [官方模型卡](https://huggingface.co/Kristen-Z/StereoViT) · [交互 Demo](https://huggingface.co/spaces/Kristen-Z/StereoViT)
- **核对范围：** v1 主文架构、立体匹配评测、DREDS 抓取、仿真及真机策略实验，和补充材料第 6–10 节；交叉核对官方项目页、模型卡、固定提交与许可。
- **通读：** 已完成
- **沉淀到：** [StereoViT](../../wiki/entities/paper-stereovit.md)

表 4 RoboTwin 2.0 是六项任务，而非整套 50 项；Hard 中 M 为 35.7%，重实现 StereoPolicy 20.8%。表 5 是另一套协议：Franka + 俯视 ZED Mini；六任务，每方法每任务共享 20 个初始摆放。StereoViT-M 的完整任务成功率为 57.5%，强基线 FoundationStereo 34.2%；抓起物体成功率分别是 84.2%、51.7%，不要混用。
