# walk-the-dog

> 来源归档

- **标题：** WalkTheDog: Cross-Morphology Motion Alignment via Phase Manifolds
- **类型：** repo（Python + Unity）
- **链接：** https://github.com/PeizhuoLi/walk-the-dog
- **Unity：** https://github.com/PeizhuoLi/walk-the-dog-unity
- **项目页：** https://peizhuoli.github.io/walkthedog/
- **会议：** SIGGRAPH 2024
- **License：** MIT License（Python 仓 `LICENSE`，Copyright 2024 Peizhuo Li，提交 `4fc3a1a` 补充；Unity 仓未见独立 LICENSE 文件）
- **上游状态：** 截至 `2026-12-06` 未归档，Python 仓最新提交 `4fc3a1a`（`2024-11-04`，`Add license`），Unity 仓最新提交 `dd1cb61`（`2024-07-19`）。
- **入库日期：** 2026-06-08
- **核对日期：** 2026-12-06
- **核对范围：** 2026-12-06 克隆 `PeizhuoLi/walk-the-dog@4fc3a1a` 与 `PeizhuoLi/walk-the-dog-unity@dd1cb61`，通读两仓 `README.md`、Python 仓 `LICENSE`、`train_vq.py`、`test_vq.py`、`offline_motion_matching.py`、`models/VQ.py`、`motion_matching/kernel.py`；未下载 Google Drive 预训练权重或运行 Unity/PyTorch 训练。
- **通读：** 已完成
- **一句话说明：** 基于向量量化周期自编码器（VQ-PAE）的无监督跨形态（人↔狗）运动对齐：将异构骨架映射至离散 1D 相位流形，配合频率缩放 motion matching 与 Unity 演示可视化。
- **沉淀到 wiki：** 是 → [`wiki/entities/walk-the-dog.md`](../../wiki/entities/walk-the-dog.md)

## 源码与管线核对

- **网络结构（`models/VQ.py`）**：`VQAE` 由 1D 卷积编码器（`convs`）、周期自编码相位提取（`pae`：1D `phase_conv` + `fft_with_nn` 估计频率 `freq_fc` + `analytical_phase` `atan2` 计算相位）、`state_fc`、`ResidualVectorQuantizer`（基于 `CVQ-VAE` 历史特征缓冲重初始化码本）与 `get_phase_manifold` + 反卷积解码器（`deconvs`）组成；可选 `PhaseDecoderTrainer` 从潜在流形预测目标通道位置。
- **Python 入口**：
  1. `train_vq.py`：在多组非配对数据集（`--load=ds1,ds2`）上联合训练各自 `VQAE` 与共享 `ResidualVectorQuantizer`（依赖 Python >= 3.11、PyTorch >= 2.1）。
  2. `test_vq.py`：加载检查点并导出 `Manifolds_{i}_final.npz`、`VQ.npz`（含 PCA 2D 投影与使用率）与 `.onnx` 模型，计算跨数据集码本重叠率（`summary_data.pickle`）。
  3. `offline_motion_matching.py`：调用 `motion_matching_kernel` 按特征 L2、起始姿态与频率比误差（比例 > 1.5 硬惩罚）检索目标形态片段，导出 `./results/motion_matching/replay_sequence.npz` 供 Unity 仓 `mm-human2dog` 场景回放。
- **Unity 仓（`walk-the-dog-unity`）**：基于 Unity `2022.3.8f1` 与 `AI4Animation/DeepPhase`、`JLPM22/MotionMatching`，负责 BVH/FBX 数据预处理导出、ONNX 相位流形可视化与 motion matching 结果回放。
