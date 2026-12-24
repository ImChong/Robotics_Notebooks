# FoundationFlow 官方源码与推理入口

- **仓库：** <https://github.com/nvidia-isaac/FoundationFlow>
- **固定提交：** <https://github.com/nvidia-isaac/FoundationFlow/tree/62f8dfbddf5872aba05513385640edcb49d37aca>
- **论文：** <https://arxiv.org/abs/2612.02196>
- **项目页：** <https://nvidia-isaac.github.io/FoundationFlow/>
- **权重：** <https://huggingface.co/nvidia/FoundationFlow>，需 HF 登录并接受许可
- **许可证：** NVIDIA License §3.3 限制非商业研究/评估；原第三方 BSD/MIT 文件保留原许可，DINOv3 源码及未改动 ViT-L/16 权重单独受 DINOv3 License 约束。
- **核对范围：** 固定版本 README、LICENSE、THIRD_PARTY_NOTICES、model_card.md，scripts/run_demo.py、foundationflow/api.py、model/factory.py、foundationflow.py、backbone.py、matching_encoder.py、motion/direct_head.py、context_encoder.py、direct_update_block.py、recurrent.py、sampling.py、rigid_prior.py、camera_motion_fusion.py、correlation.py、configs/foundationflow.yaml、utils/image_ops.py、eval/README.md、tests/test_api.py、tests/test_correlation.py；核对评测文档目录及各 benchmark 的入口。未逐文件审查第三方 ViT、CUDA 内核与所有数据构建器，未执行 GPU 推理。
- **通读：** 已完成

## 运行调用

| 实际入口 | 行为 |
|---|---|
| `scripts/run_demo.py --out_dir outputs/demo` | 读 DROID 示例 RGB、毫米 PNG 深度（除以 1000）和 3×3 K，加载 checkpoint 并调用 predict |
| `foundationflow/api.py` | from_pretrained → factory 的 weights_only checkpoint 加载、模型匹配校验、默认 GPU 否则 CPU；predict 将输入整理成 batch、填充至 16 倍数、归一化及深度缩放 |
| `model/foundationflow.py` | forward → backbone.forward_pair 获取冻结 DINOv3 与匹配金字塔 → motion_head |
| `motion/direct_head.py` | context encoder；每尺度 CorrBlock、depth_sampler、fit_rigid_motion、DirectFlowUpdateBlock；四尺度递增预测、凸上采样，默认 camera_motion_fusion_postprocess |
| `api.backproject_projective_flow` | 裁掉 padding，从源深度与预测逆深度变化反投影到两个相机端点并做差，换回米、1/m 和像素 |
| demo 输出 | scene_flow.npz（flow2d、inverse_depth_change、flow3d、depth2、intrinsics）和 visualization.png；首调用含 warm-up |
| `scripts/reproduce_paper.py` | 六个 benchmark 模块，需外部重建评测数据（README 估计约 190GB 下载、GPU）；split/QC 校验和各项容差，不是作者六项指标的现成缓存 |

`inference_precision` API 默认 bf16，在 GPU 架构不支持或 CPU 回退 fp32；相关、刚体求解仍 fp32，融合内部逐 batch 用更高精度处理。自定义 CUDA 相关核非必需；PyTorch 回退不保证相同速度。`compile=True` 优化重复尺寸，编译耗时不计入 README 时延。输入无效深度参与匹配时有掩码，但最终无效源深度的输出不应作可靠测量。默认 scale 2.0，Spring 2.31，KITTI 0.19；不适用的 scale 会静默降低准确度。公开仓是推理/评测，未包含完整训练代码。

[论文归档](../papers/foundationflow_arxiv_2612_02196.md) · [数据卡](../datasets/foundationflow-synthetic-dataset.md) · [站内实体](../../wiki/entities/paper-foundationflow.md)
