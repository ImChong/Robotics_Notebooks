# Native-RUA: Learning to Use Robots Beyond Action Policies

- **类型：** paper
- **原文：** [arXiv:2612.28879v1 HTML](https://arxiv.org/html/2612.28879v1) · [PDF](https://arxiv.org/pdf/2612.28879v1)
- **作者：** Zidong Wang 等
- **机构：** Riemann Dynamics、香港中文大学、上海交通大学、清华大学、南洋理工大学
- **核对日期：** 2026-12-22
- **核对范围：** arXiv v1 正文 §1–6、表与附录 A–F（协议、运行时、几何、SFT 与在线 RL）；公开实现另归档。 官方项目页另核。
- **通读：** 已完成

## 摘录与核验

- **接口与方法：** 用标定 RGB 解析物体三维锚点，生成可执行的 Python 子目标；接触、打滑或抓空时返回执行证据并重新规划。
- **结果口径：** RoboDojo 五维 51.3%（不含开放任务的 52.9% 是不同口径）；附录 A/B 明确训练池、评测种子与消融；附录 C/D 解释动作回执与几何有效性。
- **工程限制：** 相机标定和可见、可达的目标是前提；刚体锚点难以表达快速动态、柔性物体及长视频序列。各基准共享预训练起点，不是共享一个后训练 checkpoint。公开基准、数据与代码不等于已经在本机复现。

## 关联材料

- [独立详情](../../wiki/entities/paper-native-rua.md)
- [源码归档](../../sources/repos/native-rua.md)
- [官网归档](../../sources/sites/native-rua-project.md)
