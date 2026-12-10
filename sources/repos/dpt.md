# isl-org/DPT

> 来源归档（repo）

- **标题：** DPT — Vision Transformers for Dense Prediction
- **类型：** repo
- **组织：** Intel ISL（isl-org）
- **代码：** <https://github.com/isl-org/DPT>
- **核对快照：** [`cd3fe90`](https://github.com/isl-org/DPT/tree/cd3fe90bb4c48577535cc4d51b602acca688a2ee)
- **论文：** <https://arxiv.org/abs/2103.13413>
- **入库日期：** 2026-09-09
- **核对范围：** `README.md`、`run_monodepth.py`、`run_segmentation.py`、`dpt/models.py`、`dpt/blocks.py`、`dpt/vit.py`。
- **通读：** 已完成
- **一句话说明：** ViT 密集预测模型与推理入口实现（深度与语义分割）；[NBS](../papers/nbs_arxiv_2608_28933.md) 参考其结构作 **视差解码** 栈。
- **沉淀到 wiki：** [`wiki/entities/paper-dpt.md`](../../wiki/entities/paper-dpt.md)

## 开源边界

| 项 | 结论 |
|----|------|
| **状态** | **已开源**（单目深度与语义分割权重、推理脚本与 `dpt/` 模型定义，不含内部 MIX 6 训练脚本） |

## 核心入口与模块

- 推理脚本：`run_monodepth.py`（加载 `DPTDepthModel` 并对图像目录运行 `Resize`/`NormalizeImage`/`PrepareForNet` 与 `model.forward(sample)` 输出 16-bit 深度图）与 `run_segmentation.py`（加载 `DPTSegmentationModel`）。
- 核心实现：`dpt/models.py`（`DPT` 基类与 `DPTDepthModel` / `DPTSegmentationModel`）、`dpt/vit.py`（`forward_flex` 挂载多阶段 hook 抽取 4 个深度层的 token 并通过 `Read`/`Resample` 转为多尺度特征图）、`dpt/blocks.py`（`FeatureFusionBlock_custom` 残差卷积融合与逐级 2 倍上采样）。
