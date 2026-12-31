# DengH293/R2 — 代码与模型发布核验

- **类型：** repo
- **官方代码：** [DengH293/R2](https://github.com/DengH293/R2) · [中文 README](https://github.com/DengH293/R2/blob/0c67a22c1f0876855a3632f5b44fb13fcaf7dbc0/README.zh-CN.md)
- **项目页：** [R²](https://dengh293.github.io/r2-project-page/) · [项目页归档](../sites/r2-project-page.md)
- **论文：** [arXiv:2612.37025](https://arxiv.org/abs/2612.37025) · [论文归档](../papers/r2_arxiv_2612_37025.md)
- **权重：** [模型卡](https://huggingface.co/Dh293/R2) · [公开文件树](https://huggingface.co/Dh293/R2/tree/main)
- **许可：** 代码 MIT；权重、依赖和第三方数据各自核对许可，模型卡未标出许可。
- **核对范围：** 2026-12-27 实际读取官方 README、LICENSE、train.py、evaluate.py、configs/r2_3dmatch_original.py、configs/r2_3dmatch_retrained.py、scripts/eval_3dmatch_tta.sh、r2/models/r2.py、r2/losses.py、r2/checkpoints.py、r2/tta.py、r2/engines/eval_3dmatch.py、r2/engines/eval_kitti.py 和训练引擎关键调用；核对 HF 模型卡及文件树。只读源码，未执行 GPU 训练/推理或下载二进制权重。GitHub API 读取文件采用 main，当次 blob SHA 见下。
- **通读：** 已完成

## 源码身份与入口

- README.md blob `2a835e44a0c32a370d9ae8f3cfcd2cf95e43721d`；LICENSE blob `4c04eb10b45456632f42985e5a285add65c6cd62`。GitHub 页面显示实际训练/评测模块，不是待发布占位。
- [train.py](https://github.com/DengH293/R2/blob/main/train.py) 解析配置、依据 dataset type 调用对应训练引擎；[evaluate.py](https://github.com/DengH293/R2/blob/main/evaluate.py) 分派 `run_eval`；3DMatch TTA 另走 [scripts/eval_3dmatch_tta.sh](https://github.com/DengH293/R2/blob/main/scripts/eval_3dmatch_tta.sh) → `python -m r2.tta`。
- [r2/models/r2.py](https://github.com/DengH293/R2/blob/main/r2/models/r2.py) blob `65e89914e0a13062a5d5e705a53834bc1e40e353`：`R2.forward` 调用稀疏编码、`_sample_points`、`_assign_sparse_features`（KNN）、坐标 MLP、`AlternatingTransformer` 和位置回归 head；输出 `pred_all`/ `idx_ds`/ `P_ds` 等。
- [r2/losses.py](https://github.com/DengH293/R2/blob/main/r2/losses.py) blob `2d2973ce78a8e0d924df524a06b707f1a1ceec8c`：`cross_view_angle_loss` 仅选有效异视角邻居，radius/min_edge 过滤，随机选择两个不同邻居，计算稳定余弦差并 deadzone 平方；无有效邻居时返回零。
- [r2/engines/eval_3dmatch.py](https://github.com/DengH293/R2/blob/main/r2/engines/eval_3dmatch.py) blob `745d8a3b9eee72ac6762706a9e497dd4a9026b65`：官方对列表检查、模型严格加载、归一化/体素采样、MNN、`estimate_transform` 用 SVD 和旋转行列式修正，计算 GT 指标；[r2/tta.py](https://github.com/DengH293/R2/blob/main/r2/tta.py) blob `0923c6abdecd57ae27461db20b9e7cebd281eefd`：默认尝试 identity + 四个角度等级的八种 XYZ 符号组合，最多33 pass。选择两视角较大归一化刚性拟合残差；初次≤0.02 停止，否则首个≤0.015 停止，均不达标选最小残差；GT 只供评估。
- 原版室内配置：FPS1500、16层/512维/8头、spconv、深监督4/8/12、200 epoch、AdamW lr2e-4、batch/GPU8、坐标损失权重10、角度1、K64/radius0.25/最短边0.05/角度差容差0.001。重新训练配置只把角度权重改为10（新 checkpoint）。KITTI 有独立配置/权重，默认单次评测而非 TTA。
- HF 公开文件树显示三个独立 `.pth`，各约254 MB（总763 MB）：原论文室内、重新训练室内、KITTI；模型卡声明各为 state_dict。室内每个模型同时用于两个基准。代码以 `torch.load(weights_only=True)` 读取 plain state_dict 或 checkpoint 后严格检查模型配置；未下载文件验哈希。
- README 声明重新训练结果（非论文原始结果）：3DMatch/3DLoMatch 单次96.96/83.89%，TTA97.34/86.84%；原始分别95.28/81.63%、96.41/85.32%。代码注释涉及 OpenReview Appendix C.4，未能核查该附录，不以其叙述作为新数值的独立证明。

## 2026-12-31 复核

- [提交 0c67a22c](https://github.com/DengH293/R2/commit/0c67a22c1f0876855a3632f5b44fb13fcaf7dbc0) 仅变更英文 README 和新增中文 README；两份文档完整核读。英文 README blob `7700b65f04a83a82e13839c2d2f960d5bd4e00d7`，中文 `55692014149a72773d238d476a7ab2e7d37d5c1a`。上述模型、损失、室内评估、TTA 和 LICENSE 的 blob 与 12-27 原归档相符。
- 作者在中英文 README 中报告 Retrained 3DMatch 模型以两张 RTX4090、每卡8对点云、200 epoch 从零训练约33小时10分钟，包含验证及保存 checkpoint。四卡每卡4对可保持全局 batch 16，未给四卡实测耗时。KITTI 默认独立配置4卡、每卡4对、400 epoch；不能把室内耗时外推到 KITTI。恢复和初始化权重参数用于 `torchrun train.py`。
- HF API 当前 revision `954c61c34a506fda1168510c3c2f0d8619b1dbbf`（2026-12-25），三份权重仍可见；未新下载或运行权重。

## 工程准备

Linux + NVIDIA GPU、CUDA 12.4、Python3.10、PyTorch2.5.0、spconv-cu1202.3.6、FlashAttention2.7.3、torch-cluster/scatter、仓内 pointops CUDA 扩展。3DMatch/KITTI 点云依 README 从 PARE-Net 取得，官方评测元数据由 GeoTransformer 固定版本提供；室内训练裁剪需已有 overlap masks 或执行 `python scripts/prepare_masks.py` 预先生成。未下载第三方训练数据，不承诺用户本机 8GB 显存适配。

- [R² 主论文详情](../../wiki/entities/paper-r2-registration.md)
