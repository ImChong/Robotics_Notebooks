# ALOHA Unleashed: A Simple Recipe for Robot Dexterity

- **类型：** paper
- **原文：** [论文 PDF](https://arxiv.org/pdf/2410.13126) · [arXiv 摘要](https://arxiv.org/abs/2410.13126)
- **核对范围：** arXiv v1 全文 17 页，正文 §§1–5、表 1–3、附录 A–C；核对仿真设置、扩散步数、采集和硬件差异。
- **通读：** 已完成
- **版本指纹：** SHA-256 `ac2d8a899accbe07cfe895a30116596d188b1d449729223e97e7f6aa598ed3dc`。
- **作者项目：** https://aloha-unleashed.github.io/

## 核心摘录（归纳）

1. 方法：研究重点是更大、更广的示范和扩散策略组合，论文也在公平条件比较 ACT；不能简写成 ACT 本体加一个扩散头。
2. 指标与条件：公开论文描述真机 5 个任务逾 26,000 条示范，另有 3 个仿真任务逾 2,000 条。
3. 使用边界：结果依赖特定平台、示范覆盖和训练预算；没有验证把策略直接装到通用移动本体。

对 wiki 的映射：[ALOHA Unleashed：规模化双臂灵巧操作](../../wiki/entities/paper-aloha-unleashed.md)。

## 全文复核

真实 ShirtMessy 同尺寸小网络对照中扩散 70%、ACT/L1 25%（各 20 次）；仿真的 DoubleInsertion 小模型结果可反过来。1 秒动作块为 50 步、每步 14 维；RTX 4090 约 43 ms 生成一个块，不是每秒 50 次推理。
