# LightNav-0.5 官方权重 / Official Checkpoint

- **模型：** [LightOriginsHQ/LightNav-0.5 固定版本](https://huggingface.co/LightOriginsHQ/LightNav-0.5/tree/128c6fd6267187afc1cb5abb280a4aa082ca6fd2)，2026-12-03 核验。
- **开放范围：** API 标记未设访问门槛；文件清单含 Safetensors、处理器与分词文件、`eval_config.json` 及两套动作 RVQ 码本。未下载权重，不据此推定 Flash 或航空微调权重可获得。
- **配置：** 已读取固定提交的 `eval_config.json`；`vlnce` 和 `trackvla` 均为 10 FPS 视频配置、10 步预测，码本目录不同。10 FPS 并非实测推理吞吐。
- **许可：** 模型卡标注 Light License；具体见 [固定模型许可证](https://huggingface.co/LightOriginsHQ/LightNav-0.5/blob/128c6fd6267187afc1cb5abb280a4aa082ca6fd2/LICENSE)。
- **关联：** [官方技术发布](../blogs/lightorigins_lightnav_0_5_2026-12-03.md) · [官方实现](../repos/lightnav-0-5.md)。
