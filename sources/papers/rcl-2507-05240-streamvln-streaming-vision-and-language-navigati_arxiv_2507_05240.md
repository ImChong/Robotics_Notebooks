# StreamVLN

- **类型：** 论文原文
- **arXiv 与版本：** <https://arxiv.org/abs/2507.05240v2>
- **PDF：** <https://arxiv.org/pdf/2507.05240v2>

- **通读：** 已完成
- **核对范围：** 通读 arXiv:2507.05240v2 正文 §§I–V、算法 1、表 I–IV 与实机实验图注。

## 原文核对

- 表 I 的 R2R val-unseen 中 StreamVLN† 为 56.4 SR / 50.2 SPL，仅剪历史记忆时为 57.4 / 51.1。汇报以表内具体配置为准。空间剪枝额外需要深度与里程计，纯 RGB 模型设置要分列。
- 慢上下文和快视觉流在同一推理框架中处理，较长的视觉缓存未必改善长程导航。作者分别给出导航的 SR、SPL 和多模态问答结果。
- 对应条目：[StreamVLN](../../wiki/entities/paper-rcl-2507-05240-streamvln-streaming-vision-and-language-navigati.md)
- 源码运行入口：[internrobotics-streamvln](../repos/internrobotics-streamvln.md)。
- [官方项目页与开放状态](../sites/streamvln-project.md)
