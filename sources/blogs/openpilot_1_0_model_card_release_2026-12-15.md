# openpilot 1.0 官方技术报告与发布资料

- **原文：** [Model Card](https://blog.comma.ai/1.0release-model-card/) · [发布公告](https://blog.comma.ai/openpilot1.0/) · [Release Notes](https://blog.comma.ai/1.0release/) · [v1.0](https://github.com/commaai/openpilot/releases/tag/v1.0)
- **日期：** 2026-12-15；复核 2026-12-23（北京时间）
- **机构：** comma.ai Autonomy Team
- **核对范围：** 发布公告、Release Notes 全文（训练表、车型/驾驶员监控、MCU、AGNOS），Model Card 全文（架构、标注、预/后训练、蒸馏、内外部评测各表及引用）；开发文档首页、安全及限制全文；官方世界模型、VAE、分割模型卡。版本源码阅读与 2025 原始论文分别记录。模型卡链接的独立可交互评测报告、视频及权重二进制未逐项运行，不视作本地复现。
- **通读：** 已完成
- **代码：** [MIT openpilot v1.0](https://github.com/commaai/openpilot/tree/v1.0) · [源码归档](../repos/commaai-openpilot.md)
- **权重：** [worldmodel-4B](https://huggingface.co/commaai/worldmodel-4B) · [双视角 VAE](https://huggingface.co/commaai/vit-ae-2x-f8c32) · [comma10k-segnet](https://huggingface.co/commaai/comma10k-segnet)
- **示例代码：** [openpilot.distill/rl 固定提交](https://github.com/YassineYousfi/openpilot.distill/tree/e53db05a0c78d2a75c9f3e66af988d2a0eca941e/rl)
- **官方文档：** [ADAS](https://docs.comma.ai/) · [Safety](https://docs.comma.ai/concepts/safety/) · [Limitations](https://docs.comma.ai/limitations/)

## 核对结论

1. Springbok/Scarab 预训练可训练参数 375M/27.9M，后训练 12.5M/6.4M；共享模拟器 3.91B。视觉编码 token 数与完整时序策略输入不同；模型 action 是车辆横纵向加速度，不是直接 CAN。
2. 发布说明报告约 2M 片段预训练、10M 模拟器训练，100k/50k 两个策略后训练；模型卡补明末轮 Scarab 16k 缓存窗口。学习世界模型以记录的未来锚点监督离线训练；上线策略不访问未来。公开 worldmodel-4B 卡输入含 5 个未来锚、9 个历史与 1 个噪声目标，latent (B,15,32,16,32)、每帧 128 patch tokens；FP8 attention、NVFP4 MLP、FP8 KV。HF 样例 15 步与 1.0 报告后训练模拟器 30 步不同；不能推断统一延迟或显存。双视角 VAE 分别缩放至 3×128×256、拼接为 3×256×256，latent 32×16×32；并非端侧驾驶编码器。
3. worldmodel 模型卡链接的作者仓库实际可克隆（MIT）；读其 README、rl/README.md、actor、train 及 env/server 接口。5 Hz 模拟 rollout，服务器负责生成，train 从 plan 导出目标动作进行 MSE 更新；这是示例 DAgger-style，不是生产 TD3 完整训练代码。未下载大权重或启动推理。
4. 内部闭环评估使用深度重投影与 Gaussian splatting：高速收敛 45.68→77.78%，弯道通过率 58.82→50.98%（0.11.2→Springbok）；875 场景 AlpaSim 13.81 km/责任事件是仿真。PhysicalAI-AV 的单计划与 best-of-6 不对齐。独立报告入口：[Springbok 横向](https://commaai.github.io/model_reports/96459b27-133d-440c-9c50-3eb0f95bcb58/32768/analyse_lat_mlsim_realistic_noise.html)、[Scarab 横向](https://commaai.github.io/model_reports/b387361f-2abe-4fd3-b341-2f920dcd4aea/1/analyse_lat_mlsim_realistic_noise.html)、[WM 评估](https://commaai.github.io/model_reports/f8282f9d-d703-4d74-a533-13304937b7e6/-1/analyse_worldmodel.html)。
5. 335 支持车型是公告口径，仓库概称 325+。安全 MCU 双份校验与自检是独立机制，不代表全系统认证；驾驶员须持续监督，监控不能始终检测疲劳/分心，不能将 autospeed 视为保证交通灯、停车或避碰的功能。

- **对应 wiki：** [openpilot](../../wiki/entities/commaai-openpilot.md)

