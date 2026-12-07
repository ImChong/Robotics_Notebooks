# V-JEPA 2.1: Unlocking Dense Features in Video Self-Supervised Learning

> 来源归档（sun254667 Awesome 策展索引级）

- **通读：** 已完成
- **核对版本：** [作者原文 PDF](https://arxiv.org/pdf/2603.14482v3)（含本版本补充材料与附录，如有）。

- **列表：** [Awesome World Models](https://github.com/sun254667/awesome-world-models)
- **分组：** 44 Latent Space World Models
- **编号：** 121/571
- **入库日期：** 2026-08-10
- **arXiv：** 2603.14482
- **出处：** arXiv 2026
- **论文：** <https://arxiv.org/abs/2603.14482>
- **代码：** <https://github.com/facebookresearch/vjepa2>

- **Highlights（清单）：** Unlocks dense features in video self-supervised learning.
- **沉淀到 wiki：** [`wiki/entities/paper-sa-2603-14482-v-jepa-2-1-unlocking-dense-features-in-video-sel.md`](../../wiki/entities/paper-sa-2603-14482-v-jepa-2-1-unlocking-dense-features-in-video-sel.md)

---

## 开源边界（步骤 2.5）

| 已发布 | 备注 |
|--------|------|
| 清单条目元数据 | 本 source 为策展摘录，非全文转存 |
| 代码/权重 | 以项目页 / GitHub 实际链接为准；清单标注见上 |

## 对 wiki 的映射

- 实体页：[`wiki/entities/paper-sa-2603-14482-v-jepa-2-1-unlocking-dense-features-in-video-sel.md`](../../wiki/entities/paper-sa-2603-14482-v-jepa-2-1-unlocking-dense-features-in-video-sel.md)
- 列表实体：[`wiki/entities/awesome-world-models.md`](../../wiki/entities/awesome-world-models.md)

## 原文通读补记（2026-12-07）

- §2：上下文 token 同时有预测目标，并在编码器多个深度层级施加自监督；附录 A–B 分开记录预训练与蒸馏，蒸馏用冻结教师且仅以最后层监督，不是原样重复深层损失。
- §3.3 表 6：Franka 杯子任务一阶规划在相同 CEM 配置下，V-JEPA 2→2.1 抓取 60%→70%，到达和拿放仍为 100%／80%；改为 8 步规划后 2.1 抓取为 80%，但报告时间从 3 秒增至 14 秒，不能归因于模型更换本身。
- 附录 C–D 分列冻结特征探针及评测协议，并消融高分辨率冷却和仅末层／多层探针。机器人结果使用动作条件预测器加 MPC，不能把预训练编码器当成开箱即用的 VLA。
