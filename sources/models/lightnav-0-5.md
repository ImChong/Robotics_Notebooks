# LightNav-0.5 官方权重 / Official Checkpoint

- **模型：** [LightOriginsHQ/LightNav-0.5 固定版本](https://huggingface.co/LightOriginsHQ/LightNav-0.5/tree/128c6fd6267187afc1cb5abb280a4aa082ca6fd2)，2026-12-03 核验。
- **开放范围：** API 标记未设访问门槛；文件清单含 Safetensors、处理器与分词文件、`eval_config.json` 及两套动作 RVQ 码本。未下载权重，不据此推定 Flash 或航空微调权重可获得。
- **配置：** 已读取固定提交的 `eval_config.json`；`vlnce` 和 `trackvla` 均为 10 FPS 视频配置、10 步预测，码本目录不同。10 FPS 并非实测推理吞吐。
- **许可：** 模型卡标注 Light License；具体见 [固定模型许可证](https://huggingface.co/LightOriginsHQ/LightNav-0.5/blob/128c6fd6267187afc1cb5abb280a4aa082ca6fd2/LICENSE)。
- **关联：** [官方技术发布](../blogs/lightorigins_lightnav_0_5_2026-12-03.md) · [官方实现](../repos/lightnav-0-5.md)。


## 2026-12-24 模型版本复核

[固定权重 2f5524f](https://huggingface.co/LightOriginsHQ/LightNav-0.5/tree/2f5524f492214654855180ee17fdc7bd86ec6180)；Hugging Face API 显示公开、不 gated，4,549,853,696 BF16 参数，`model-00001-of-00001.safetensors` 9,099,796,856 B（约 9.10 GB、8.47 GiB），非运行时显存；整个仓库 usedStorage 9,122,758,404 B。两套 RVQ manifest/三个码本及 Jacobian 文件均在清单中。模型卡全景 DT 82.8%、论文表 V 82.1%，按各自材料区分。账号可查询模型列表只有 LightNav-0.5、LightNav-0、Light-O1-Preview，未见 2B、Flash 0.8B 或专家 checkpoint。未下载大权重或实跑 GPU。

- 实读 [eval_config.json](https://huggingface.co/LightOriginsHQ/LightNav-0.5/blob/2f5524f492214654855180ee17fdc7bd86ec6180/eval_config.json)、[VLN RVQ manifest](https://huggingface.co/LightOriginsHQ/LightNav-0.5/blob/2f5524f492214654855180ee17fdc7bd86ec6180/action_tokenizer/vlnce/manifest.json) 与 [tracking RVQ manifest](https://huggingface.co/LightOriginsHQ/LightNav-0.5/blob/2f5524f492214654855180ee17fdc7bd86ec6180/action_tokenizer/trackvla/manifest.json)：均 64 历史帧额度、10 FPS、10 步、100 个坐标档位，三层各 256 码字，30维特征，`prior_se2_diff`，停机码 [69,178,56]，dt=0.1s；默认 VLN 机体限速 1.52m/s、3.142rad/s，tracking 限速 3.75m/s、1.57rad/s。两套码本分开，实际预测接口不能被论文抽象格式代替。
