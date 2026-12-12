# Geosubprobe: Understanding Geometric Representations in Self-Supervised Vision Transformers via Subspace Intervention

> 来源归档（ingest）

- **标题：** Understanding Geometric Representations in Self-Supervised Vision Transformers via Subspace Intervention
- **类型：** paper
- **arXiv：** 2607.01987
- **出处：** ECCV 2026
- **项目页：** <https://zhou-weichen.github.io/Geosubprobe-project/>
- **论文：** <https://arxiv.org/abs/2607.01987>
- **代码：** <https://github.com/Zhou-Weichen/Geosubprobe>
- **入库日期：** 2026-09-12
- **最后更新：** 2026-09-12
- **一句话说明：** 对收敛后的线性探针权重做 SVD 子空间干预，揭示 DINOv2/MAE 等自监督 ViT 如何编码可压缩的几何信号。

## 核心论文摘录

### 1) 问题与动机

- **核心贡献：** 对收敛后的线性探针权重做 SVD 子空间干预，揭示 DINOv2/MAE 等自监督 ViT 如何编码可压缩的几何信号。
- **机构：** 富山大学（University of Toyama）等

### 2) 方法要点

- 详见项目页与 arXiv PDF；本 source 为导航归档，不复述全文。

### 3) 开源与复现

- **开放程度：** 已开源
- [`sources/repos/zhou-weichen-geosubprobe.md`](../repos/zhou-weichen-geosubprobe.md)

## 对 wiki 的映射

- 实体页：[`wiki/entities/paper-sa-2607-01987-geosubprobe.md`](../../wiki/entities/paper-sa-2607-01987-geosubprobe.md)
- 项目页：[`sources/sites/geosubprobe-project.md`](../sites/geosubprobe-project.md)

## 本轮一手核对

- **通读：** 已完成
- [arXiv 2607.01987v1 全文](https://arxiv.org/html/2607.01987v1)：§1–6、表 1/2、图 1–8、局限。原文链接的作者 [项目页](https://zhou-weichen.github.io/Geosubprobe-project/) 和 [b2425a7](https://github.com/Zhou-Weichen/Geosubprobe/tree/b2425a724050f5fb7d809f9e2d416e1715072dbe) README & eval_subspace.py 用于核对现有工程；未复现实验。
- 三层读出衡量可读性差距；线性权重右奇异基给干预方向，对残差、随机、对齐子空间使用同一冻结骨干与固定头。论文 Fig. 6 的任务层峰值限 DINOv2/NYUv2。项目后来加入 DINOv3 分析，不混入 v1 原文报告。
