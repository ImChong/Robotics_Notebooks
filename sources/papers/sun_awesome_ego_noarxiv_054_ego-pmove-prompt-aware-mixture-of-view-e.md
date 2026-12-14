# Ego-PMOVE: Prompt-aware Mixture of View Experts Network for Egocentric Gaze Prediction

> 来源归档（sun254667 Awesome 策展索引级）

- **核对范围：** 通读 [AAAI 40(10) 正式版 PDF](https://ojs.aaai.org/index.php/AAAI/article/download/37808/41770) 的 8565–8572 页，核对架构图、消融、缺失外视角实验和三套基准；发布页未列可运行源码。DOI 10.1609/aaai.v40i10.37808。
- **通读：** 已完成
- **列表：** [Awesome Egocentric Vision](https://github.com/sun254667/awesome-egocentric-vision)
- **分组：** 25 Gaze Attention & Intention Prediction
- **编号：** 054/249
- **入库日期：** 2026-08-10
- **arXiv：** （无 / 非 arXiv）
- **出处：** AAAI 2026
- **论文：** <https://ojs.aaai.org/index.php/AAAI/article/view/37808>
- **代码：** 未在清单中标注

- **Highlights（清单）：** First method exploring cross-view gaze correlation, prompt-driven multi-view expert mixture architecture
- **沉淀到 wiki：** [`wiki/entities/paper-sa-ego-054-ego-pmove-prompt-aware-mixture-of-view-experts-n.md`](../../wiki/entities/paper-sa-ego-054-ego-pmove-prompt-aware-mixture-of-view-experts-n.md)

---

## 开源边界（步骤 2.5）

| 已发布 | 备注 |
|--------|------|
| 清单条目元数据 | 本 source 为策展摘录，非全文转存 |
| 代码/权重 | 以项目页 / GitHub 实际链接为准；清单标注见上 |

## 对 wiki 的映射

- 实体页：[`wiki/entities/paper-sa-ego-054-ego-pmove-prompt-aware-mixture-of-view-experts-n.md`](../../wiki/entities/paper-sa-ego-054-ego-pmove-prompt-aware-mixture-of-view-experts-n.md)
- 列表实体：[`wiki/entities/awesome-egocentric-vision.md`](../../wiki/entities/awesome-egocentric-vision.md)

## 正式版核对

- 论文使用 PDM 分离跨视角共享特征和独有特征，MOVE 用三支专家和软路由融合，VQGD 解码热图。
- 表 1 记录 EgoMe 验证集的同设置消融，表 5 测试外视角丢弃，表 6–7 报告跨视角与两套单视角基准。
