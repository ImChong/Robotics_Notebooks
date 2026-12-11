# Canonical Policy: Learning Canonical 3D Representation for SE(3)-Equivariant Policy
- **核对范围：** 已提取并通读 arXiv:2505.18474 PDF 全文（`pdftotext`，95808 字符），核对核心方法、实验设定及开源/代码状态。
- **通读：** 已完成

> 来源归档（ingest · T-RO 操作学习 5 篇精选 第 02/5）

- **标题：** Canonical Policy: Learning Canonical 3D Representation for SE(3)-Equivariant Policy
- **类型：** paper
- **T-RO 分类：** 02 三维与手物表征
- **机构：** 浙江大学；普渡大学
- **出处：** IEEE T-RO 2026 · arXiv:2505.18474
- **论文链接：** <https://arxiv.org/abs/2505.18474> · 项目页 <https://zhangzhiyuanzhang.github.io/cp-website/>
- **入库日期：** 2026-07-08
- **一句话说明：** 将点云观测统一映射到 **规范化 3D 坐标系**，使观测→动作映射满足 **SE(3) 等变**；仿真平均 +18.0%、真机 +39.7%。

## 核心摘录（策展，非全文）

- 建立 **三维规范化表征** 理论：无论物体如何旋转/平移，先归一化到标准坐标系决策，再反变换执行。
- 不依赖记忆特定视角/姿态，而从 **几何对称性** 提取泛化。
- 12 个仿真任务 + 4 个真机任务，16 种配置（颜色/形状/视角/平台）。

## 对 wiki 的映射

- [paper-tro-manip-02-canonical-policy](../../wiki/entities/paper-tro-manip-02-canonical-policy.md)
- [tro-manip-category-02-representation](../../wiki/overview/tro-manip-category-02-representation.md)

## 参考来源（原始）

- 论文：<https://arxiv.org/abs/2505.18474>
- 项目页：<https://zhangzhiyuanzhang.github.io/cp-website/>
- 微信公众号编译：[wechat_shenlan_tro_manip_5_papers_survey.md](../blogs/wechat_shenlan_tro_manip_5_papers_survey.md)
