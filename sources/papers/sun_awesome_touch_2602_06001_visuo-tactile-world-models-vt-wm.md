# Visuo-Tactile World Models (VT-WM)

> 来源归档（sun254667 Awesome 策展索引级）

- **列表：** [Awesome Touch](https://github.com/sun254667/awesome-touch)
- **分组：** Visuo-Tactile World Models
- **编号：** 065/065
- **入库日期：** 2026-08-10
- **arXiv：** 2602.06001
- **出处：** arXiv 2026
- **论文：** <https://arxiv.org/abs/2602.06001>
- **代码：** 未在清单中标注

- **Highlights（清单）：** First multi-task visuo-tactile world model capturing physics of contact through touch reasoning; 33% better object permanence, 29% better compliance with laws of motion; zero-shot real-robot experiments achieve up to 35% higher success.
- **沉淀到 wiki：** [`wiki/entities/paper-sa-2602-06001-visuo-tactile-world-models-vt-wm.md`](../../wiki/entities/paper-sa-2602-06001-visuo-tactile-world-models-vt-wm.md)

---

- **核对范围：** 2026-12-07，通读 arXiv:2602.06001v1 正文及附录 A–F，含触觉预测、Algorithm 1 与真机失败示例。
- **通读：** 已完成

## 开源边界（步骤 2.5）

| 已发布 | 备注 |
|--------|------|
| 清单条目元数据 | 本 source 为策展摘录，非全文转存 |
| 代码/权重 | 以项目页 / GitHub 实际链接为准；清单标注见上 |

## 对 wiki 的映射

- 实体页：[`wiki/entities/paper-sa-2602-06001-visuo-tactile-world-models-vt-wm.md`](../../wiki/entities/paper-sa-2602-06001-visuo-tactile-world-models-vt-wm.md)
- 列表实体：[`wiki/entities/awesome-touch.md`](../../wiki/entities/awesome-touch.md)

## 本批核对

- **机制**　多指 Digit 360 与外部 RGB、本体状态按时戳对齐到 6 FPS。用 Sparsh-X 编触觉、冻结 Cosmos 编视觉，学习动作条件的双模态 rollout。CEM 评估末帧视觉潜变量到目标图距离，触觉通过状态预测间接参与。
- **评测**　附录 C 的按钮和记号笔是留出轨迹，形变可显示接触事件，精确接触位置仍有偏差。推果、擦布与堆叠的真机案例显示视触模型可减轻纯视觉 rollout 的接触遗漏。
- **适用范围**　CEM 通常预测两秒，计算开销使控制采用分块开环。物体和场景固定，试验仅扰动初始机器人状态，尚无新材质物体和不同传感器泛化证据。

- [论文页面](https://arxiv.org/abs/2602.06001v1)
- [论文 PDF](https://arxiv.org/pdf/2602.06001v1)
