# Sim-to-Real via Sim-to-Sim: Data-efficient Robotic Grasping via Randomized-to-Canonical Adaptation Networks · RCAN：把随机化图像映射到标准仿真外观：原文核对

- **原文：** [arXiv 1812.07252v3 摘要](https://arxiv.org/abs/1812.07252v3) · [完整 PDF](https://arxiv.org/pdf/1812.07252v3)
- **核对日期：** 2026-12-12
- **通读：** 已完成
- **证据定位：** §III–V、图 2、表 I 与训练细节。
- **PDF 指纹：** 14 页，SHA-256 `42adb8e0dbc32a25abd618fd441f0f8fdf26493345d3fa5e7a21cc8d32323476`。

## 核对记录

- 方法：RCAN 从随机外观学习重建同一模拟场景的标准外观，并预测深度和分割等辅助目标；部署时真实 RGB 先经过标准化，再进入抓取策略。方向与 SimGAN 精炼合成图像不同。
- 证据与口径：表 I 的零真实训练抓取结果为 70%，直接用标准图训练约 21%，直接域随机化为 33%–37%；加 5,000 次真实抓取训练后为 91%。零真实训练不等于没有做真实评测。
- 复现边界：论文针对抓取而非通用操作；QT-Opt 的公开线索不等于 RCAN 整套训练与真机代码。

本文本归档保留固定原文入口、指纹和核对结果，不重分发 PDF；未运行论文训练或真机。
