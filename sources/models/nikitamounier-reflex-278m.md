# Reflex-278M 公开预训练权重

- **原文：** [模型卡/配置/溯源](https://huggingface.co/nikitamounier/reflex-278m/tree/683ef52689b2f6872ef51b4ef0181b3bdc774829)
- **固定 HF revision：** `683ef52689b2f6872ef51b4ef0181b3bdc774829`
- **通读：** 已完成
- **核查范围：** 2026-12-29 读取 README、config.json、provenance.json 全文与 HF files metadata。公开、non-gated，`model.safetensors` 1,103,520,192 bytes，HF LFS SHA-256 与 provenance.json 一致（`fc5040053eede7e2dd323ff7839e9b1e16fb073b5786f1981b9dd8efec807f4d`）；未下载整权重、未实际推理。模型卡未声明权重 license；代码许可不自动覆盖权重。

275,872,778 参数（名义 278M）、step 114,000、21,570,048 windows。width 1024、24 层、16 query/4 KV heads，FFN 2816，单 embodiment embedding；64 文本 token 上限，4 秒 history，20 步 horizon。T5-base、DINOv2-base 冻结编码器另行下载（固定 revisions 见 config.json）。数据为 [HiFi-UMI-2K](https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/tree/a53b7b5784afdd50b2fda9195c9f724ef75ffdaf)，HF 同 revision、公开且数据许可 CC BY 4.0；原始数据未下载。该模型卡限定离线和仿真研究，硬件安全与任务成功未验证。

- **对应节点：** [Reflex](../../wiki/entities/nikitamounier-reflex.md)
