---
type: entity
tags: [repo, motion-retargeting, cross-embodiment, quadruped, humanoid, siggraph, nvidia]
status: complete
updated: 2026-12-06
summary: "WalkTheDog（SIGGRAPH 2024）用向量量化周期自编码器（VQ-PAE）与相位流形实现人↔狗无监督跨形态运动对齐；Python 训练/导出 + Unity 可视化与 motion matching 演示。"
original: ../../sources/repos/walk_the_dog.md
related:
  - ../concepts/motion-retargeting.md
  - ./pan-motion-retargeting.md
  - ../concepts/character-animation-vs-robotics.md
  - ../methods/robot-motion-retargeting-workflow.md
  - ../methods/motion-retargeting-gmr.md
sources:
  - ../../sources/repos/walk_the_dog.md
---

# WalkTheDog

## 一句话定义

**WalkTheDog**（*Cross-Morphology Motion Alignment via Phase Manifolds*，SIGGRAPH 2024，MIT License）由 Peizhuo Li 等提出并开源 [Python 模块](https://github.com/PeizhuoLi/walk-the-dog) 与 [Unity 可视化工程](https://github.com/PeizhuoLi/walk-the-dog-unity)，用 **向量量化周期自编码器（VQ-PAE）** 将人形与四足（狗）动作无监督映射到共享 **相位流形（phase manifold）**，支持无需成对数据或关节对应的跨形态 motion matching。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VQ-PAE | Vector-Quantized Periodic Autoencoder | 结合 FFT 相位提取与残差向量量化的周期自编码器 |
| MM | Motion Matching | 基于特征、姿态与频率比误差的片段检索 |
| ONNX | Open Neural Network Exchange | Unity 端实时相位流形与推理模型格式 |
| Retargeting | Motion Retargeting | 跨骨架运动映射与对齐 |
| MoCap | Motion Capture | 源自 DeepPhase / AI4Animation 数据管线的动作数据 |

## 为什么重要

- **无监督跨形态语义对齐范式**：无需人↔狗配对动作或手工关节拓扑映射，通过离散化的共享相位码本在语义与周期节律层面对齐双足与四足运动。
- **与几何 IK / 学习式映射互补**：区别于几何逆运动学（[GMR](../methods/motion-retargeting-gmr.md)）或基于部位注意力的动画重定向（[PAN](./pan-motion-retargeting.md)），本工作聚焦相位流形与 motion matching 检索，可为「动物 ↔ 人形/四足」跨形态数据增广提供上游思路。

## 核心机制

- **周期相位编码与向量量化（`models/VQ.py`）**：`VQAE` 先经 1D 卷积（`convs`）与层归一化提取特征，`pae` 分支通过 `phase_conv` + `fft_with_nn`（实部 FFT 功率谱接 `freq_fc`）估计频率 $f$，再由 `analytical_phase`（`atan2`）解析相位 $p$；同时主干均值特征经 `state_fc` 送入 `ResidualVectorQuantizer`（复用 CVQ-VAE 历史特征缓冲 `UpdateModule` 防码本坍缩），量化后的状态与谐波基 $(\cos, \sin)$ 经 `get_phase_manifold` 合成相位流形并反卷积重建原运动窗口。可选 `PhaseDecoderTrainer` 进一步从流形解码预测目标位置通道。
- **频率缩放 Motion Matching（`motion_matching/kernel.py`）**：`motion_matching_kernel` 对源形态逐窗提取相位特征与主周期频率，在目标形态 `MotionMatchingDatabase` 中以 `distance_feature + weight_pose * distance_pose + weight_frequency * scale_error` 检索最近邻窗口（频率比超过 `1.5` 施加高额惩罚 `10000`），拼接输出连续帧索引序列 `replay_sequence.npz`。

## 源码运行时序图

入口：训练 `python train_vq.py --load=ds1,ds2 --save=./path`；评估导出 `python test_vq.py --save=./pre-trained/human-dog`；离线检索 `python offline_motion_matching.py --preset_name=human2dog --target_id=3`。

```mermaid
sequenceDiagram
  participant Tr as train_vq.py main()
  participant DS as dataset.py create_dataset_from_args
  participant Net as models/VQ.py VQAE + ResidualVectorQuantizer
  participant Ts as test_vq.py main()
  participant MM as offline_motion_matching.py
  participant DB as motion_matching/kernel.py + Database
  participant UN as walk-the-dog-unity

  Tr->>DS: 读取 ./Datasets 下多形态数据（无配对）
  Tr->>Net: create_model_from_args 构建各形态 VQAE 与共享 RVQ
  loop 每个 epoch 与数据类目
    Tr->>Net: network(pae_input) 提取 FFT 频率/相位并量化流形
    Tr->>Tr: 计算重建 MSE + VQ 损失（可选 PhaseDecoderTrainer）
    Tr->>Net: VQs.reinitialize() + optimizer.step()
  end
  Ts->>Net: 载入最新 *_Channels.pt 与 *_Channels_VQ.pt
  Ts->>Ts: 导出 Manifolds_*_final.npz、VQ.npz、.onnx 与 summary_data.pickle
  MM->>DB: prepare_dataset_only + 构建 MotionMatchingDatabase
  MM->>DB: motion_matching_kernel 按特征/姿态/频率比匹配目标帧
  DB-->>MM: export_npz 写入 ./results/motion_matching/replay_sequence.npz
  UN->>UN: Unity 2022.3 场景 mm-human2dog 回放匹配动画与相位流形
```

图依据：`PeizhuoLi/walk-the-dog@4fc3a1a` 与 `PeizhuoLi/walk-the-dog-unity@dd1cb61`（2026-12-06 核对），通读两仓 `README.md`、Python 仓 `LICENSE`、`train_vq.py`、`test_vq.py`、`offline_motion_matching.py`、`models/VQ.py` 与 `motion_matching/kernel.py`；未下载 Google Drive 权重或运行 Unity/PyTorch。

## 工程实践

- **Python 环境与数据准备**：Python 仓要求 **Python >= 3.11**、`pytorch == 2.1.1`、`onnx == 1.16.0`、`numpy == 1.26.4`、`scikit-learn == 1.4.2`（`environment.yml` 测试于 Ubuntu 20.04）。预训练模型与 Human-Loco / Dog 数据需按 README 从 Google Drive 下载后置于 `./Datasets` 与根目录。
- **Unity 预处理与可视化**：Unity 仓（`Unity 2022.3.8f1 Apple Silicon`）依赖从 [AI4Animation](https://github.com/sebastianstarke/AI4Animation) 改编的预处理工具链（`AI4Animation -> Tools -> Data Exporter` 导出 `Velocities,Positions,Rotations`），并可用 `VQPhaseImporter` 导入自定义训练得到的 `.npz` 流形与 ONNX 模型。

## 局限与风险

- **动画流形对齐而非物理机器人控制**：方法在运动学与相位流形空间做 motion matching，不包含机器人 URDF 关节限位、足地接触力学或力矩约束，不能直接下发机器人真机控制，落地仍需动力学重定向或 RL 跟踪策略。
- **双仓外部依赖与许可差异**：Python 仓于 `2024-11-04`（`@4fc3a1a`）补齐 MIT License，但配套 `walk-the-dog-unity` 仓根目录未见独立 LICENSE 文件；预训练权重与数据集托管于外部 Google Drive，链接可达性依赖第三方托管。
- **验证边界**：本次仅完成 Python 与 Unity 仓源码及文档静态通读，未下载外部权重或运行训练与 Unity 场景回放。

## 关联页面

- [Motion Retargeting](../concepts/motion-retargeting.md)
- [PAN Motion Retargeting](./pan-motion-retargeting.md)
- [Character Animation vs Robotics](../concepts/character-animation-vs-robotics.md)
- [Robot Motion Retargeting Workflow · 机器人动作重定向流程](../methods/robot-motion-retargeting-workflow.md)：在共享相位流形上无监督对齐人形与四足运动，为跨形态动作重定向提供非逐关节映射的语义对齐思路。
- [GMR: 通用动作重定向](../methods/motion-retargeting-gmr.md)：与基于几何逆运动学的 GMR 通用动作重定向形成对比，前者侧重相位语义对齐，后者侧重骨架几何约束映射。

## 参考来源

- [walk-the-dog 仓库归档](../../sources/repos/walk_the_dog.md)（含 2026-12-06 Python 与 Unity 双仓状态及一手源码通读核对：`PeizhuoLi/walk-the-dog@4fc3a1a`、`PeizhuoLi/walk-the-dog-unity@dd1cb61`）

## 推荐继续阅读

- 项目页：<https://peizhuoli.github.io/walkthedog/index.html>
- GitHub（Python 模块）：<https://github.com/PeizhuoLi/walk-the-dog>
- GitHub（Unity 工程）：<https://github.com/PeizhuoLi/walk-the-dog-unity>
