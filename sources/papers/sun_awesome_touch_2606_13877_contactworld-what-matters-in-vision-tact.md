# ContactWorld: What Matters in Vision-Tactile World Models for Contact-Rich Manipulation

> 来源归档（sun254667 Awesome 策展索引级）

- **列表：** [Awesome Touch](https://github.com/sun254667/awesome-touch)
- **分组：** Visuo-Tactile World Models
- **编号：** 060/065
- **入库日期：** 2026-08-10
- **arXiv：** 2606.13877
- **出处：** arXiv 2026
- **论文：** <https://arxiv.org/abs/2606.13877>
- **代码：** 未在清单中标注

- **Highlights（清单）：** Benchmark and systematic empirical study of vision-tactile world models across 12 contact-rich tasks; finds spatially structured and temporally continuous representations achieve strongest planning performance.
- **沉淀到 wiki：** [`wiki/entities/paper-sa-2606-13877-contactworld-what-matters-in-vision-tactile-worl.md`](../../wiki/entities/paper-sa-2606-13877-contactworld-what-matters-in-vision-tactile-worl.md)

---

- **核对范围：** 2026-12-08，通读 arXiv:2606.13877v3 正文 §I–VI，含预测跨度、触觉消融、两种实机配置与 Tables IX–X。
- **通读：** 已完成

## 开源边界（步骤 2.5）

| 已发布 | 备注 |
|--------|------|
| 清单条目元数据 | 本 source 为策展摘录，非全文转存 |
| 代码/权重 | 以项目页 / GitHub 实际链接为准；清单标注见上 |

## 对 wiki 的映射

- 实体页：[`wiki/entities/paper-sa-2606-13877-contactworld-what-matters-in-vision-tactile-worl.md`](../../wiki/entities/paper-sa-2606-13877-contactworld-what-matters-in-vision-tactile-worl.md)
- 列表实体：[`wiki/entities/awesome-touch.md`](../../wiki/entities/awesome-touch.md)

## 本批核对

- **机制**　统一训练动作条件的潜状态预测器，用目标表征做滚动优化。TacFF 用深度及两个切向分量；同一 Panda GelSight Mini 派生 TacRGB 与 TacFF，reBot 上用独立硬件采 TacArray 与 TacFF。
- **评测**　Panda 每项配置共 120 轮，点云、点云加 TacRGB、点云加 TacFF 的平均成功率分别 31.7%、45.0%、55.8%。reBot 插销的最优配置为点云加 TacFF 24/30，遮挡搜索由腕视加 TacFF 得到 15/30。
- **适用范围**　共 900 条真机 rollout。reBot 的对照同时变了硬件和表示，各配置分别训练；跨度增加仍有误差积累，论文验证个体技能，尚未验证多段长时任务。

- [论文页面](https://arxiv.org/abs/2606.13877v3)
- [论文 PDF](https://arxiv.org/pdf/2606.13877v3)
