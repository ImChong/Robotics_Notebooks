# Coupled real-synthetic domain adaptation for real-world deep depth enhancement

- **通读：** 已完成
- **完整原文：** [格拉斯哥大学归档的作者接受稿](https://eprints.gla.ac.uk/214086/1/214086.pdf)（封面加正文、附录与参考文献共 15 页，封面 DOI 与正式期刊条目一致）。
- **复核定位：** §III–IV 方法与渐进训练；§V-C 表 IV（PDF 第 9 页）与表 V（第 11 页）；§V-D 未见相机仅定性评估；§VI 及附录（第 13 页起）确认逐帧限制和网络结构。

> 来源归档（LongchaoDa AwesomeSim2Real 策展索引级）

- **列表：** [AwesomeSim2Real](https://github.com/LongchaoDa/AwesomeSim2Real)
- **分组：** Observation / Domain Adaptation
- **编号：** 030/139
- **入库日期：** 2026-09-18
- **arXiv：** （无 / 非 arXiv）
- **出处：** IEEE Transactions on Image Processing
- **论文：** <https://ieeexplore.ieee.org/document/9076884>
- **代码：** 未在清单中标注
- **Highlights（清单）：** LongchaoDa AwesomeSim2Real 收录；分组 Observation / Domain Adaptation。 本页为策展索引级节点，细节以原文为准。
- **沉淀到 wiki：** [`wiki/entities/paper-as-030-coupled-real-synthetic-domain-adaptation-for-rea.md`](../../wiki/entities/paper-as-030-coupled-real-synthetic-domain-adaptation-for-rea.md)

---

## 开源边界（步骤 2.5）

| 已发布 | 备注 |
|--------|------|
| 清单条目元数据 | 保留原索引；全文由上方机构档案提供 |
| 代码/权重 | 以项目页 / GitHub 实际链接为准；清单标注见上 |

## 对 wiki 的映射

- 实体页：[`wiki/entities/paper-as-030-coupled-real-synthetic-domain-adaptation-for-rea.md`](../../wiki/entities/paper-as-030-coupled-real-synthetic-domain-adaptation-for-rea.md)
- 列表实体：[`wiki/entities/awesome-sim2real.md`](../../wiki/entities/awesome-sim2real.md)

## 2026-12-13 一手证据核对

- ScanNet 表 IV 使用按 SSIM 筛选的 500 对样本；渐进训练和端到端版本 RMSE 为 0.1511 m 与 0.1543 m。比较的是该协议下的深度恢复，不是全 ScanNet 或闭环机器人表现。
- 表 V 的 0.0288 s 是 640×480 深度增强模型在 Titan XP 上的处理时间，不是整条感知到控制的延迟。RealSense D435 与 NYU-V2 无用于此对比的真值，论文只给定性图。
