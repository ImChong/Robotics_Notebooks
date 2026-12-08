# GaussianDream: A Feed-Forward 3D Gaussian World Model for Robotic Manipulation

> 来源归档（sun254667 Awesome 策展索引级）

- **列表：** [Awesome World Models](https://github.com/sun254667/awesome-world-models)
- **分组：** 812 Manipulation
- **编号：** 301/571
- **入库日期：** 2026-08-10
- **arXiv：** 2605.20752
- **出处：** arXiv 2025
- **论文：** <https://arxiv.org/abs/2605.20752>
- **代码：** 未在清单中标注

- **Highlights（清单）：** Feed-forward 3D Gaussian world model for robotic manipulation.
- **沉淀到 wiki：** [`wiki/entities/paper-sa-2605-20752-gaussiandream-a-feed-forward-3d-gaussian-world-m.md`](../../wiki/entities/paper-sa-2605-20752-gaussiandream-a-feed-forward-3d-gaussian-world-m.md)

---

- **核对范围：** 2026-12-07，通读 arXiv:2605.20752v2 正文 §1–5、附录 A–G，含伪深度、场景流、损失、真机布置与延迟分析。
- **通读：** 已完成

## 开源边界（步骤 2.5）

| 已发布 | 备注 |
|--------|------|
| 清单条目元数据 | 本 source 为策展摘录，非全文转存 |
| 代码/权重 | 以项目页 / GitHub 实际链接为准；清单标注见上 |

## 对 wiki 的映射

- 实体页：[`wiki/entities/paper-sa-2605-20752-gaussiandream-a-feed-forward-3d-gaussian-world-m.md`](../../wiki/entities/paper-sa-2605-20752-gaussiandream-a-feed-forward-3d-gaussian-world-m.md)
- 列表实体：[`wiki/entities/awesome-world-models.md`](../../wiki/entities/awesome-world-models.md)

## 本批核对

- **机制**　TGE 将多帧 VGGT 特征聚合为前缀。当前高斯头回建深度与颜色，未来头仅更新中心，复用非位置属性，以伪深度和掩码后的 3D 场景流监督。部署只保留前缀。
- **评测**　LIBERO、RoboCasa Human-50 与实机平均成功率分别为 98.4%、54.8% 和 50.0%。附录 Fig. 8 中删除辅助头的部署配置为每动作块 531 ms，保留时为 569 ms。
- **适用范围**　短程预测仅移动高斯中心，外观、尺度和旋转沿用当前模板。LIBERO 的平均 98.4% 略低于表内 LingBot-VA 的 98.5%，空间与目标子任务分别最优。

- [论文页面](https://arxiv.org/abs/2605.20752v2)
- [论文 PDF](https://arxiv.org/pdf/2605.20752v2)
