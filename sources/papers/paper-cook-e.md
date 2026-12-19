# COOK-E: Beyond Solo Tasks, Towards Human-Robot Collaboration in Long-Horizon Kitchen Tasks

- **原文：** [作者发布](https://arxiv.org/abs/2612.27404v1) · [PDF](https://arxiv.org/pdf/2612.27404v1)。
- **核对范围：** arXiv v1。34 页，正文 §1–5、附录 A–F、图 1–21 的说明及可提取标注、表 1–12。PDF 可提取至第 34 页；没有逐像素复查全部插图。
- **通读：** 已完成
- **复现边界：** 真机按每任务三次试验，策略结果会受伙伴、协议和网络影响；不能解读为一切人机合作都比单人差。 未运行外部代码或模型。
- [固定版本的源码入口](https://github.com/worv-ai/COOK-E/blob/96de6290107e0ea63ae6a5facb1bf36d11db1512/cooke/evaluation/hrc_metrics/__main__.py)（静态核对，未执行）

- **正文核对补记：** 真机同一平台，人工遥操作和自主 π0.5 均 100% 完成，前者团队效率 +0.69、贡献 27.6%，后者分别 −0.23、0%。40 个匹配的前沿代理×任务×通信条件里，真机有 39 个团队效率低于单人基线。附录 E 只有五名团队内部参与者；真机在模型调用期间保持当前姿态，延迟感知仿真仍继续执行已接受的动作，因此两者的延迟机制不能视为完全一致。
