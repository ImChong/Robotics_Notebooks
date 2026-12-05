# SpecWAM：草拟与纠偏加速世界动作模型 | SpecWAM: Unlocking Real-Time World Action Models in One GPU-Hour with Draft-and-Correct Decoding

- **版本：** arXiv:2612.05210v1，2026-12-03 提交
- **作者：** Yuye Li、Liulei Li、Ruoyu Qi、Guanghui Ren、Wei-Shi Zheng、Wenguan Wang
- **机构：** 浙江大学；深圳 Loop Area Institute；智元机器人；中山大学
- **arXiv：** <https://arxiv.org/abs/2612.05210v1>
- **官方 HTML：** <https://arxiv.org/html/2612.05210v1>
- **官方 PDF：** <https://arxiv.org/pdf/2612.05210v1>
- **核对范围：** 官方 PDF 共 14 页，核对正文、评测、结论及附录（§2–5、附录 A–D、算法 1 与表 1–6）；图表以官方 HTML 和 PDF 为准。
- **通读：** 已完成

## 核心摘录（归纳）

1. §3 与附录 A：学生读取固定教师条件；低噪副本用于检查及修正，高噪副本用于重绘，一次 batch 2 调用。
2. 表 3 与 §4：直接执行通过验收的草稿为 71.40%，对照完整两分支流程的 91.24%；纯噪重绘为 88.00%。
3. 表 5–6：0.53 GPU 小时是草稿学生训练；FastWAM 410.77 → 93.65 → 17.35 ms 的第三列加入 BIE 与文本缓存。
4. 附录 D：共同去噪视频和动作的架构没有相同的主干可缓存性；实验未做真机验证。

## 对 wiki 的映射

- [SpecWAM：草拟与纠偏加速世界动作模型](../../wiki/entities/paper-specwam.md)
