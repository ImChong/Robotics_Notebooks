# Benchmarking and Improving Robot Policies under Timing Shifts of Uncontrolled Partners

- **作者与团队：** Hyeongmin Lee、Seonghu Jeon 等（Maum.ai 等）。
- **原文：** [版本记录](https://arxiv.org/abs/2612.17541v1) · [正文](https://arxiv.org/html/2612.17541v1) · [PDF](https://arxiv.org/pdf/2612.17541v1)。2026-12-10 提交。
- **通读：** 已完成
- **核对范围：** 方法、实验协议、结果和局限。
- **项目页：** [CollaParte：协作搭档节奏偏移评测](https://worv-ai.github.io/collaparte/)。
- **公开源码：** [固定提交 a27cc3e4](https://github.com/worv-ai/collaparte/tree/a27cc3e4fac4d8ac463cd37deab1ce9ebd0d5629)。公开评测、训练入口；README 列数据与检查点下载指引，代码 Apache-2.0；外部资产各有许可。仅静态核对，未安装或运行。

## 本次复核

2026-12-15：复核论文表 2 的原速度、长停和 0.5×/1.5× 快慢扰动；oracle gate 使用特权状态，不与可部署的三种 Fermata 混记。[资产数据页](https://huggingface.co/datasets/SeonghuJeon/collaparte-assets)。
