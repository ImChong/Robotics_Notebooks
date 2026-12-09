# SANA-WM

- **类型：** 论文原文
- **PDF：** <https://arxiv.org/pdf/2605.15178v1>

- **通读：** 已完成

- **核对范围：** 通读第 1–6 节、图 2–7、表 1–4 与附录 A–G，含长视频 refiner、位姿标注、量化与评测协议

## 原文核对

- LTX2 压缩后用 15 层逐帧 GDN 和 5 层 softmax。UCPE 在潜帧级跟随相机，Plücker 逐原始帧补足 VAE 的 8 帧步幅。表 2 的难路径旋转误差由 10.02° 经 refiner 降至 8.34°，占用从 51.1 GB 升至 74.7 GB。
- 对应条目：[SANA-WM](../../wiki/entities/paper-sa-2605-15178-sana-wm-efficient-minute-scale-world-modeling-wi.md)
