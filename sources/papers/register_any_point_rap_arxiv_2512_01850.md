# RAP: Register Any Point: Scaling 3D Point Cloud Registration by Flow Matching

> 来源归档（ingest）

- **标题：** Register Any Point: Scaling 3D Point Cloud Registration by Flow Matching
- **类型：** paper
- **arXiv：** 2512.01850
- **出处：** ECCV 2026
- **项目页：** <https://register-any-point.github.io/>
- **论文：** <https://arxiv.org/abs/2512.01850>
- **代码：** <https://github.com/PRBonn/RAP>
- **入库日期：** 2026-09-12
- **最后更新：** 2026-09-12
- **一句话说明：** 把多视角点云配准写成条件流匹配生成，单阶段直接生成已配准点云并恢复各视角位姿。

## 核心论文摘录

### 1) 问题与动机

- **核心贡献：** 把多视角点云配准写成条件流匹配生成，单阶段直接生成已配准点云并恢复各视角位姿。
- **机构：** 波恩大学（University of Bonn）；斯坦福大学（Stanford University）

### 2) 方法要点

- 详见项目页与 arXiv PDF；本 source 为导航归档，不复述全文。

### 3) 开源与复现

- **开放程度：** 已开源
- [`sources/repos/prbonn-rap.md`](../repos/prbonn-rap.md)

## 对 wiki 的映射

- 实体页：[`wiki/entities/paper-sa-2512-01850-register-any-point.md`](../../wiki/entities/paper-sa-2512-01850-register-any-point.md)
- 项目页：[`sources/sites/register-any-point.md`](../sites/register-any-point.md)

## 本轮一手核对

- **通读：** 已完成
- [arXiv 2512.01850v2 原文](https://arxiv.org/html/2512.01850v2)：§1–5，补充材料 A–F，图/表含跨域 pairwise、multi-view、室内稀疏、严格阈值和离线 SLAM。核对对应官方仓 README 及 demo.py，固定 [876d48d](https://github.com/PRBonn/RAP/tree/876d48dda5ea6003911ce4b3ac43b4ac085e9502)。
- §3.3 每步刚体投影与最终位姿恢复有不同职责；§4.5 即使在多视角规模占优也有全局注意力成本。A5000 表 2 的 test 8.9 秒/样本不能换算成在线里程计频率，附录的 SLAM 标为离线。
