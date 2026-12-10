# DiffCoTune 论文来源归档（arXiv 原文）
- **核对范围：** 已提取并核对 arXiv:2505.24068 官方全文（PDF `pdftotext` / arXiv HTML 全文文本）的核心方法、实验设置与局限。
- **通读：** 已完成

## 元数据

- **题目：** DiffCoTune: Differentiable Co-Tuning for Cross-domain Robot Control
- **作者：** Lokesh Krishna, Sheng Cheng, Junheng Li, Naira Hovakimyan, Quan Nguyen（USC / UIUC）
- **预印本：** https://arxiv.org/abs/2505.24068（arXiv 提交日期 2025-05-29，cs.RO，v1）
- **PDF：** https://arxiv.org/pdf/2505.24068
- **代码：** arXiv 页与 PDF 均未给出官方实现链接（PDF 视频处为占位 "link"）；截至入库日未见 DiffCoTune 官方代码
- **入库日期：** 2026-11-06（全文通读，正文至参考文献 [52]，PDF 中未见附录）

## 一句话说明

用可微仿真器（MJX）与可微控制器，对仿真器参数 β 与控制器参数 θ 做交替梯度协同调参，目标域仅用约 5 次 rollout 完成迁移。

## 为什么保留

作为 wiki 实体页 [paper-notebook-diffcotune-differentiable-co-tuning-for-cross-do](../../wiki/entities/paper-notebook-diffcotune-differentiable-co-tuning-for-cross-do.md) 的一手原文锚点，支撑方法、实验数字与局限的核对。

## 对 wiki 的映射

- [paper-notebook-diffcotune-differentiable-co-tuning-for-cross-do](../../wiki/entities/paper-notebook-diffcotune-differentiable-co-tuning-for-cross-do.md)
- 深读笔记归档：[humanoid_pnb_diffcotune.md](humanoid_pnb_diffcotune.md)
