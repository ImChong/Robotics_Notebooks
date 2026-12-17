# DINOv3 · Meta 官方实现核查

- **仓库：** [facebookresearch/dinov3](https://github.com/facebookresearch/dinov3)；核查提交 [6876159](https://github.com/facebookresearch/dinov3/tree/6876159a11b4df116f30f667f8c9888617df0751)，日期 2026-11-30。
- **核对范围：** 官方 README、MODEL_CARD.md、LICENSE.md、hubconf.py、dinov3/hub/backbones.py、dinov3/models/vision_transformer.py，以及预训练、Gram anchoring 和高分辨率适配的发布入口；静态阅读，未下载权重或执行训练。
- **公开范围：** ViT/ConvNeXt 骨干及部分任务头、训练配方、评测脚本可查；预训练权重通过官方门户申请，不能据此认定原始大规模训练数据可下载或完整可复现。
- **授权入口：** [Meta DINOv3 License Agreement](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/LICENSE.md) · [模型卡](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/MODEL_CARD.md) · [权重获取](https://ai.meta.com/resources/models-and-libraries/dinov3-downloads/)。代码和已分发权重按 DINOv3 自定义协议，不是 MIT 或 Apache-2.0；部署或再分发前按实际版本核对条款。
- **真实接口：** 本地 Torch Hub → `dinov3_vits16` → 构造 ViT 并读权重；正常 `model(x)` 返回 CLS 路径，不会同时返回 patch。稠密任务调用 `forward_features` 读取 `x_norm_patchtokens`，或用 `get_intermediate_layers` 取指定层特征。

- **2026-12-17 复核：** 官方默认分支仍指向上述提交；查 `dinov3_vits16` 的 `embed_dim=384`、`patch_size=16` 和 `get_intermediate_layers` 默认输出。后者先剥离 CLS / register token，`reshape=True` 再按高、宽还原特征网格；此次为静态核对。

- [知识库详情](../../wiki/entities/paper-rcl-2508-10104-dinov3.md)
