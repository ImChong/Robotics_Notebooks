# InitFree-SfM: When Initialization-Free Bundle Adjustment Meets Learned Structure-from-Motion

- **版本：** arXiv:2611.31516v1；提交时间 11 月 23 日（arXiv UTC 日期）
- **作者／机构：** Simon Weber 等；牛津大学、慕尼黑工业大学、MCML、汉阳大学与隆德大学
- **核对日期：** 2026-11-30
- **核对范围：** 官方 PDF 主文 §1–7、补充消融与随机初始化协议，检查表 1、3–7 和 README；官方仓库快照 2b2263d 仅 README，论文算法未见可运行发布。
- **通读：** 已完成

- [原文入口](https://arxiv.org/abs/2611.31516v1) · [PDF](https://arxiv.org/pdf/2611.31516v1) · [HTML](https://arxiv.org/html/2611.31516v1)
- [作者提供的入口](https://github.com/simonwebertum/initfree-sfm)

## 原文定位

- **研究问题：** 低重叠或误匹配时，优化代理目标很小并不保证坐标能升级为正确的欧氏结构。
- **方法链路：** RGB 图像 → 学习匹配与度量深度 → 深度一致轨迹 → dOSE 联合优化 → 度量细化。
- **证据口径：** 表 1 中 LaMAR、ETH3D 的相机位姿 AUC@20° 为 80.99 和 85.81；严格 AUC@1° 为 20.23 和 44.40，低于 COLMAP+SP+LG 的 24.72 和 57.88。这里的位姿误差由相对旋转与符号不敏感平移方向组成，不是绝对尺度精度。消融显示联合细化的约束组合比只看优化目标更能解释最终精度。
- **复现边界：** 需要可靠的匹配和学习深度，已知内参更有利；低重叠若导致验证图碎裂，先验仍不够。随机姿态不是无先验，公开仓库在核对版本只有简介。
