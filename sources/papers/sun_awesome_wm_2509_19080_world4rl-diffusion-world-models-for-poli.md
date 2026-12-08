# World4RL: Diffusion World Models for Policy Refinement with RL for Robotic Manipulation

> 来源归档（sun254667 Awesome 策展索引级）

- **列表：** [Awesome World Models](https://github.com/sun254667/awesome-world-models)
- **分组：** 812 Manipulation
- **编号：** 343/571
- **入库日期：** 2026-08-10
- **arXiv：** 2509.19080
- **出处：** arXiv 2025
- **论文：** <https://arxiv.org/abs/2509.19080>
- **代码：** 未在清单中标注
- **项目页：** <https://world4rl.github.io>
- **Highlights（清单）：** Diffusion world models for policy refinement with RL.
- **沉淀到 wiki：** [`wiki/entities/paper-sa-2509-19080-world4rl-diffusion-world-models-for-policy-refin.md`](../../wiki/entities/paper-sa-2509-19080-world4rl-diffusion-world-models-for-policy-refin.md)

---

- **核对范围：** 2026-12-07，通读 arXiv:2509.19080v2 正文 §I–VI，含 Algorithm 1 和 Tables I–IV。
- **通读：** 已完成

## 开源边界（步骤 2.5）

| 已发布 | 备注 |
|--------|------|
| 清单条目元数据 | 本 source 为策展摘录，非全文转存 |
| 代码/权重 | 以项目页 / GitHub 实际链接为准；清单标注见上 |

## 对 wiki 的映射

- 实体页：[`wiki/entities/paper-sa-2509-19080-world4rl-diffusion-world-models-for-policy-refin.md`](../../wiki/entities/paper-sa-2509-19080-world4rl-diffusion-world-models-for-policy-refin.md)
- 列表实体：[`wiki/entities/awesome-world-models.md`](../../wiki/entities/awesome-world-models.md)

## 本批核对

扩散转移用 two-hot 连续动作条件，PPO 在冻结模型中用分类器的二元奖励学习。Table III 的六项 Franka 任务各 20 次，平均成功率 93.3%，BC 为 68.3%。作者指出视觉分辨率与模型容量仍会限制仿真保真度。

- [论文页面](https://arxiv.org/abs/2509.19080v2)
- [论文 PDF](https://arxiv.org/pdf/2509.19080v2)
