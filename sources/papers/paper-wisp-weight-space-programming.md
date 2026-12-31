# WISP：直接写权重的灵巧手策略 / WISP: Dexterous Manipulation Policies from Scratch via Weight Space Programming

> 来源归档（paper）

- **标题：** WISP: Dexterous Manipulation Policies from Scratch via Weight Space Programming
- **作者：** Ziqian Wang、Haoyang Wu、Fan Yang、Dmitry Berenson（密歇根大学；Samsung Research America）
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2612.29333v1>（2026-12-17 投稿）
- **PDF：** <https://arxiv.org/pdf/2612.29333v1>
- **一句话说明：** 用视觉语言模型在试验之间写小网络的结构与权重，试验中仅让小网络用关节与触觉反馈闭环控制。
- **核对范围：** 通读 v1 正文 §§I–VI、图 1–2、表 I–II；无单独附录。参考文献仅定位。arXiv v1 当时未给官方项目或源码链接。2026-12-31 复核原文 6 页（正文、图表、参考文献定位）；官方项目版 PDF 亦 6 页，新增项目地址、WeightBench 相关工作参考与附录表 III，已核读差分及全部六项网络结构。两份 PDF 正文实验数字一致。
- **项目主页：** <https://um-arm-lab.github.io/wisp/>
- **项目版 PDF：** <https://um-arm-lab.github.io/wisp/WISP.pdf?v=121971e>（SHA-256 121971e895d331cd08f0844266aa934b5ea3161d8d3ee194dea8c79f0ca51e4b）
- **代码：** 官网标注 Coming soon（2026-12-31）；未提供运行实现、权重或记录全集。
- **通读：** 已完成

## 项目版补充与评测口径

最新项目版附录表 III 为各任务的最终网络结构、权重和偏置参数数。网球 46→18（846 参数），PVC 管 45→79→17（4,994），螺丝刀旋转 45→215→64→17（24,819），螺丝刀对准 45→50→64→17（6,669），螺母对准旋入 45→190→64→17（22,069），瓶盖 45→78→17（4,931）。六项均用相邻仿射层参数公式核算一致，未运行原模型。

表 I 螺丝刀旋转 WISP 30.8 次平均开发试验、88.13%，PPO 275,594 次累计训练 rollout、87.50%；两者不等于同算力，PPO 取最早达到相近成功率的 checkpoint。表 II 真机网球 4 次开发试验、3.3 分钟，不包含另外 30 次固定策略评测。见 [官方项目页核读](../sites/wisp-weight-space-programming.md)。

## 对 Wiki 的映射

- [WISP：直接写权重的灵巧手策略](../../wiki/entities/paper-wisp-weight-space-programming.md)
