# Isaac-GR00T N1.6 固定版本归档
- **来源：** <https://github.com/NVIDIA/Isaac-GR00T/tree/5dc80c4afd726b34faad1d8f7e007a13b34e4c88>
- **版本：** n1.6.1-release 5dc80c4afd726b34faad1d8f7e007a13b34e4c88；原 n1.6-release ead52833afbbf4243f8cd5e7664f48a94de03b19
- **日期：** 2026-12-25
- **通读：** 已完成
- **核对范围：** README 完整正文，根 LICENSE；配置 `gr00t/configs/model/gr00t_n1d6.py`，`gr00t/model/gr00t_n1d6/gr00t_n1d6.py` 的前向、动作积分，`processing_gr00t_n1d6.py` 的预处理、解码，`gr00t/policy/gr00t_policy.py` 的观测校验/推理，服务与微调启动脚本。未遍读训练/环境所有实现，未下载完整权重或 GPU 运行。
- **模型配置：** <https://huggingface.co/nvidia/GR00T-N1.6-3B/blob/main/config.json>，<https://huggingface.co/nvidia/GR00T-N1.6-3B/blob/main/processor_config.json>；实际 padding horizon 50、action/state dim 128、4 步推理。解码按当前 embodiment 的 delta_indices、统计量和字段语义裁剪与反变换。G1 专用处理器 <https://huggingface.co/nvidia/GR00T-N1.6-G1-PnPAppleToPlate/blob/main/processor_config.json> 有 30 个 action delta_indices，区别于 base 的 GR1 16。
- **许可：** 固定 LICENSE 根文件限制非商业科研，且列有额外用途排除；README 仍显示 Apache-2.0 片段，不能据此概括全仓。模型权重另有限制非商用 research/evaluation。
- **导读：** [N1.6 实体](../../wiki/entities/paper-gr00t-n1-6.md)，[平台主线](../../wiki/entities/isaac-gr00t.md)。
