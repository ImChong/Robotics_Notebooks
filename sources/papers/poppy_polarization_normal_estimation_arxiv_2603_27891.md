# Poppy: Poppy: Polarization-based Plug-and-Play Guidance for Enhancing Monocular Normal Estimation

- **原文固定版本：** [arXiv:2603.27891v1](https://arxiv.org/html/2603.27891v1)；HTML 快照 SHA-256 4ed7fbcc066365df3f76e4078fb752e82f740f54d5c210ecc45fd00f8188f471。
- **通读：** 已完成
- **核对范围：** v1 正文、Figs. 1–9、Tables 1–5、透视和折射率补充实验；核对官方两个 CLI 入口。
- **核对发现：** Table 1 比较多个 RGB 基座上加偏振引导的法线误差；Table 2 单独讨论 PISR 上的透视投影，不与不同仿真场景的误差平均混读。

> 来源归档（ingest）

- **标题：** Poppy: Polarization-based Plug-and-Play Guidance for Enhancing Monocular Normal Estimation
- **类型：** paper
- **arXiv：** 2603.27891
- **出处：** ECCV 2026 Oral
- **项目页：** <https://irnkim.github.io/poppy/>
- **论文：** <https://arxiv.org/abs/2603.27891>
- **代码：** <https://github.com/irnkim/poppy>
- **入库日期：** 2026-09-12
- **最后更新：** 2026-09-12
- **一句话说明：** 测试时用单次偏振测量与可微渲染损失，在不重训 RGB 法线骨干的前提下细化单目表面法线。

## 核心论文摘录

### 1) 问题与动机

- **核心贡献：** 测试时用单次偏振测量与可微渲染损失，在不重训 RGB 法线骨干的前提下细化单目表面法线。
- **机构：** 石溪大学（Stony Brook University）

### 2) 方法要点

- 详见项目页与 arXiv PDF；本 source 为导航归档，不复述全文。

### 3) 开源与复现

- **开放程度：** 已开源
- [`sources/repos/irnkim-poppy.md`](../repos/irnkim-poppy.md)

## 对 wiki 的映射

- 实体页：[`wiki/entities/paper-sa-2603-27891-poppy-polarization-normal-estimation.md`](../../wiki/entities/paper-sa-2603-27891-poppy-polarization-normal-estimation.md)
- 项目页：[`sources/sites/poppy-project.md`](../sites/poppy-project.md)
