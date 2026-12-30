# Gamma-Zero 官方项目

- **原文：** https://gamma0-robotics.github.io/
- **论文：** https://arxiv.org/abs/2612.44265
- **代码：** https://github.com/Gamma-Robot/Gamma-Zero
- **模型：** https://huggingface.co/GammaRobotics/Gamma-Zero
- **核对范围：** 2026-12-30 官方项目 HTTP200，正文、方法、结果、16项实机任务视频入口与2项扰动入口；Hugging Face 模型卡及 API 固定 revision 7ab351e267cd6ac5b8020b2c37bb0917339d0ef2，非 gated、55文件合计139,663,697,042 bytes。没有下载权重或观看所有视频。
- **通读：** 已完成
- **映射：** [Gamma-Zero](../../wiki/entities/paper-gamma-zero.md) · [论文](../papers/gamma-zero-2612-44265.md) · [代码](../repos/gamma-zero.md)

十个仿真策略、共享 VAE 与三套 prompt 表；仅权重约124.79GiB，单 checkpoint 12.17GiB + VAE 2.63GiB（不含 GPU 激活等）。模型卡说明公开评测归档是仿真，而论文 §4.3 有真实机器人试验；两者不能混为公开可运行的真机部署。
