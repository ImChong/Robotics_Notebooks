# FP8 Formats for Deep Learning（arXiv:2209.05433）

- **类型：** paper
- **作者：** Paulius Micikevicius、Dusan Stosic、Neil Burgess、Marius Cornea、Pradeep Dubey、Richard Grisenthwaite、Sangwon Ha、Alexander Heinecke、Patrick Judd、John Kamalu、Naveen Mellempudi、Stuart Oberman、Mohammad Shoeybi、Michael Siu、Hao Wu（NVIDIA / Arm / Intel）
- **核对范围：** 已提取并核对 arXiv:2209.05433v2 PDF 原文（`pdftotext`，33117 字符），核对 Abstract、Section 1–3 与 Table 1 编码规范。
- **通读：** 已完成
- **原文：** [摘要](https://arxiv.org/abs/2209.05433) · [PDF](https://arxiv.org/pdf/2209.05433)

## 核心摘录

1. **双格式分工（E4M3 / E5M2）**：E4M3（4 位指数、3 位尾数，bias=7）为扩展动态范围不表示无穷大且仅保留单一 NaN 编码（`S.1111.111₂`），最大正规数为 `1.75 × 2⁸ = 448`，最小正规数为 `2⁻⁶`，最小次正规数为 `2⁻⁹`；E5M2（5 位指数、2 位尾数，bias=15）遵循 IEEE 754 无穷大与 NaN 约定，最大正规数为 `1.75 × 2¹⁵ = 57,344`，最小正规数为 `2⁻¹⁴`，最小次正规数为 `2⁻¹⁶`。
2. **训练前向与反向分工**：前向传播的权重与激活偏好 E4M3（更高精度），反向传播的梯度偏好 E5M2（更宽动态范围，指数位宽与 IEEE FP16 一致），配合 per-tensor 缩放因子将张量映射到 FP8 可表示区间。
3. **相对 16 位与 INT8 的定位**：在 CNN、RNN 与最高 175B 参数 Transformer 上保持超参数不变即可匹配 16 位训练精度；在推理与训练后量化（PTQ）中，FP8 的非线性浮点采样对长尾异常值比定点 INT8 更稳健。
