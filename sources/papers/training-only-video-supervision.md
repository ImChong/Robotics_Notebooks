# 仅训练时使用未来视频监督｜Future Prediction as Training-Only Video Supervision for Pretrained VLA Policies

- **原文：** [arXiv:2610.34593v4](https://arxiv.org/abs/2610.34593v4) · [HTML 全文](https://arxiv.org/html/2610.34593v4) · [PDF](https://arxiv.org/pdf/2610.34593v4)
- **作者：** Hanwen Cui、Yuanyuan Li、Qing Guo、Zhida Zhang、Chao Chen、Xi Chen、Jie Cao。
- **机构：** 中国科学院自动化研究所 MAIS & NLPR、中国科学院大学人工智能学院、Gengine、中南大学计算机学院。
- **版本：** 2026-10-25 首次提交，2026-11-29 修订至 v4。
- **配套：** [项目页核查](../sites/training-only-video-supervision.md) · [官方仓库核查](../repos/training-only-video-supervision.md)。
- **核对范围：** v4 PDF 共 19 页及对应 HTML；正文 §§1–5、图表和补充材料 §§1–6，包括配对可视化、WAM 消融与局限。
- **通读：** 已完成

| 原文锚点 | 核对摘要 |
|---|---|
| 正文 §3、图 2；补充 §§1.1–1.3、表 S1–S2 | 动作损失和有效未来 latent 的流匹配损失共同更新共享视觉语言表征；视频损失不直接更新私有动作专家。训练使用随机或预训练视频专家的变体，部署全部移除视频分支。 |
| 正文 §4.2；补充 §§2.1–2.2、3.1–3.2 | RoboTwin 的五个变体共享预训练 π₀.₅ 与 50k 步预算；π₀.₅ 的 RoboTwin 与标准 LIBERO 数字是已发布参考，Plus 来自作者评测。 |
| 正文 §4.3；补充 §§2.3–2.4、3.3–4 | 四项 ALOHA 任务同训练预算和演示，基线 34/80、TOVS 49/80；限定 30 秒、无人干预。图示和演示为选定样例。 |
| 补充 §§5–6、表 S11–S13 | FastWAM 与 OpenWAM 的单独消融在标准或 Clean 条件通常获益，但 Random 条件中的对照均未改善。不能把这些结果当作 TOVS 在未见任务的直接消融。 |

## 对 Wiki 的映射

- [论文实体](../../wiki/entities/paper-training-only-video-supervision.md)
