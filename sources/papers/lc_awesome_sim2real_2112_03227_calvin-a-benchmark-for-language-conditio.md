# CALVIN: A Benchmark for Language-Conditioned Policy Learning for Long-Horizon Robot Manipulation Tasks

> 来源归档（LongchaoDa AwesomeSim2Real 策展索引级）

- **列表：** [AwesomeSim2Real](https://github.com/LongchaoDa/AwesomeSim2Real)
- **分组：** Robotics Environments
- **编号：** 092/139
- **入库日期：** 2026-09-18
- **arXiv：** 2112.03227
- **出处：** IEEE Robotics and Automation Letters (RA-L) 2022
- **论文：** <https://arxiv.org/abs/2112.03227>
- **代码：** <https://github.com/mees/calvin>
- **通读：** 已完成
- **核对范围：** 2026-11-21 核对 arXiv:2112.03227v4 PDF 全文 1,168 行及官方仓 `mees/calvin@fa03f01`
- **Highlights（清单）：** 4 套 PyBullet 场景 A/B/C/D（7-DoF Franka Panda + 34 操作任务），~24h 遥操作 VR Play Data（~2.4M 步，仅 1% 带 MiniLM 语言标注）；1,000 条 5 步连续长程链（LH-MTLC）；MCIL 在 D→D 单子任务成功率 53.9%、5 连贯 0.08%，在零样本 A,B,C→D 下跌至 38.6%（RGB+D 为 43.7%、5 连贯 0%）。
- **沉淀到 wiki：** [`wiki/entities/calvin-benchmark.md`](../../wiki/entities/calvin-benchmark.md)

---

## 开源边界（步骤 2.5）

| 已发布 | 备注 |
|--------|------|
| 清单条目元数据 | 本 source 为策展摘录，非全文转存 |
| 代码/权重 | 以项目页 / GitHub 实际链接为准；清单标注见上 |

## 对 wiki 的映射

- 实体页：[`wiki/entities/calvin-benchmark.md`](../../wiki/entities/calvin-benchmark.md)
- 列表实体：[`wiki/entities/awesome-sim2real.md`](../../wiki/entities/awesome-sim2real.md)

## 2026-12-25 原文复核

重新阅读 arXiv v4 10 页正文 I–VI 与附录 A–B，Fig.2、8、9 和附录 B 是本次修改直接依据。Fig.2 明确区分 7 维笛卡尔与 8 维关节动作，30 Hz，MCIL 使用世界坐标绝对动作；静态/腕部 RGB-D 为 200×200/84×84，触觉 120×160×2，本体 15 维。Fig.8 中 MTLC 单任务率与 LH-MTLC 链首率不同，D→D 为 53.9% vs 48.9%；ABC→D 为 38.6% vs 20.2%（静态 RGB）。附录 A 判据依赖两时刻环境状态变化；附录 B 采用 64 帧窗口、前半窗无任务成功、后半窗首次成功才标注，记录 389 条不同语言指令。保持既有独立 canonical 节点。
