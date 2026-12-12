# DIDO（arXiv:2609.15570）

> 来源归档（paper）

- **标题：** DIDO: Distilling Interaction-Centric Dynamics into One-Step Denoising for World Action Models
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2609.15570>
- **PDF：** <https://arxiv.org/pdf/2609.15570>
- **项目页：** <https://loveju1y.github.io/DIDO/>
- **代码：** <https://github.com/LoveJu1y/DIDO-WAM>
- **入库日期：** 2026-09-16
- **一句话说明：** 把多步 WAM 去噪蒸馏为一步，用交互实体 bbox token + DINOv3 对齐，避免背景保留、接触动态丢失。

## 开源状态

- **已开源**（步骤 2.5 核查，2026-09-16）

## 核心摘录

分布匹配外，对夹爪/目标物/交互区域做 bbox 推理 token；DINOv3 特征对齐目标物表征。

**文内指标：** LIBERO 99.0%、LIBERO-Plus 76.6%、RoboTwin 92.0%（作者报告）；含真机长程与泛化实验。

## 对 wiki 的映射

- [paper-dido-wam](../../wiki/entities/paper-dido-wam.md)
- [12 篇技术地图](../../wiki/overview/vla-deploy-12-papers-technology-map.md)

## 版本化原文复核

- **固定原文：** <https://arxiv.org/pdf/2609.15570v4>
- **核对范围：** 方法及表 1–3、附录 C.4 真机分段评分、附录 E 局限。
- **通读：** 已完成

v4 表 3 的 full DIDO 在 LIBERO／LIBERO-Plus 为 99.0%／76.3%，而直接截断为一步是 96.5%／66.8%；108 ms 对 Fast-WAM-IDM 871 ms 为同表端到端推理对照。表 1 的 RoboTwin clean/randomization 分别 91.7%／92.0%，平均 91.9%。

**边界：** 夹爪和物体边界框只能提供粗粒度交互监督，在严重遮挡或形变接触时会失真。附录 C.4 的真机结果按最远完成阶段给分，不是二元成功率。
