# Genie: Generative Interactive Environments

> 来源归档（sun254667 Awesome 策展索引级）

- **通读：** 已完成
- **核对版本：** [作者原文 PDF](https://arxiv.org/pdf/2402.15391v1)（含本版本补充材料与附录，如有）。

- **列表：** [Awesome World Models](https://github.com/sun254667/awesome-world-models)
- **分组：** 47 General Foundation World Models
- **编号：** 148/571
- **入库日期：** 2026-08-10
- **arXiv：** 2402.15391
- **出处：** arXiv 2024
- **论文：** <https://arxiv.org/abs/2402.15391>
- **代码：** 未在清单中标注
- **项目页：** <https://sites.google.com/view/genie-2024/home>
- **Highlights（清单）：** Google DeepMind's generative interactive environments.
- **沉淀到 wiki：** [`wiki/entities/paper-sa-2402-15391-genie-generative-interactive-environments.md`](../../wiki/entities/paper-sa-2402-15391-genie-generative-interactive-environments.md)

---

## 开源边界（步骤 2.5）

| 已发布 | 备注 |
|--------|------|
| 清单条目元数据 | 本 source 为策展摘录，非全文转存 |
| 代码/权重 | 以项目页 / GitHub 实际链接为准；清单标注见上 |

## 对 wiki 的映射

- 实体页：[`wiki/entities/paper-sa-2402-15391-genie-generative-interactive-environments.md`](../../wiki/entities/paper-sa-2402-15391-genie-generative-interactive-environments.md)
- 列表实体：[`wiki/entities/awesome-world-models.md`](../../wiki/entities/awesome-world-models.md)

## 原文通读补记（2026-12-07）

- §2：时空视频 tokenizer 离散化帧；潜在动作模型在训练中用相邻帧推断离散动作；自回归动力学用历史和选定动作生成未来帧。11B 指主要模型规模，潜在索引不是已标注的键盘或机器人控制命令。
- §3：除平台游戏画面，还用另训的真实机器人视频模型演示动作可控性，并在 CoinRun 用潜在动作标注新视频做行为克隆；这不等于 11B 主模型已在实体机器人执行新技能。§5 报告约 1 FPS、16 帧记忆及长程幻觉局限。
- 附录 A–F：包括扩展生成、Platformers 数据筛选、tokenizer／动作／动力学训练、扩展实验、行为克隆和可在单块中档加速器复现的小型 CoinRun 设置。作者未为本文发放主训练集；小规模设置不等于 11B 结果可直接复现。
