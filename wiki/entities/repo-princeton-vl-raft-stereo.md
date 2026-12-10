---
type: entity
status: complete
project_id: repo-princeton-vl-raft-stereo
updated: '2026-12-10'
tags:
- repo
- github
summary: princeton-vl/RAFT-Stereo 的独立仓库级详情；3DV 2021 多尺度循环极线相关体双目视差估计官方 PyTorch 实现。
code: https://github.com/princeton-vl/RAFT-Stereo
repository_owner: princeton-vl
original:
- ../../sources/repos/repo-princeton-vl-raft-stereo.md
sources:
- ../../sources/repos/repo-princeton-vl-raft-stereo.md
related:
- ../methods/robot-visual-perception.md
- ../methods/visual-representation-learning.md
---

# RAFT-Stereo 仓库详情 | princeton-vl/RAFT-Stereo

## 一句话定义

`princeton-vl/RAFT-Stereo` 是 3DV 2021 最佳学生论文《RAFT-Stereo》的官方开源实现，基于多尺度循环更新场变换从校正后的双目图像对估计像素级水平视差（而不是仅凭单目图像恢复米制深度）。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| RAFT | Recurrent All-Pairs Field Transforms | 源自光流估计的全对相关性与循环场迭代更新架构 |
| GRU | Gated Recurrent Unit | 门控循环单元，本仓以 3 级多分辨率 `ConvGRU` 迭代更新视差增量 |
| EPE | End-Point Error | 端点误差，双目视差预测与真值间的像素误差均值指标 |
| RVC | Robust Vision Challenge | 鲁棒视觉挑战赛，README 提供了 ECCV 2022 竞赛改进权重入口 |

## 为什么重要

在双目机器人深度感知与稠密三维重建中，传统的 3D 卷积代价体方法在高分辨率输入下显存开销呈立方级增长，且难以跨数据集泛化。`RAFT-Stereo` 将全对相关搜索限制在水平极线一维相关金字塔内，并以多级分辨率（1/8、1/16、1/32）的 `ConvGRU` 循环残差更新取代笨重的 3D 代价聚合，不仅在 Middlebury、ETH3D 与 KITTI 上具备强跨域泛化能力，还提供 `raftstereo-realtime` 与 `corr_sampler` CUDA 加速变体，是后续众多机器人双目立体匹配算法的重要基线。

## 核心机制与资料入口

核心模型定义在 `core/raft_stereo.py` 的 `RAFTStereo`，配合 `core/extractor.py`、`core/corr.py` 与 `core/update.py` 运行：

- **双目特征与上下文提取（`core/extractor.py`）**：默认由 `BasicEncoder` 提取左右图 256 维密集匹配特征（`fnet`，采用 InstanceNorm），由 `MultiBasicEncoder` 从左图提取多尺度隐藏状态初值与上下文特征（`cnet`）；开启 `--shared_backbone` 可共享主干以提速。
- **一维极线相关金字塔（`core/corr.py`）**：`CorrBlock1D` 计算同一行高度下所有水平像素对内积相关性并沿宽度池化构建 `corr_levels=4` 级金字塔；为兼顾显存或速度，支持默认 `reg`、省显存 `alt`（`PytorchAlternateCorrBlock1D`）以及需编译 `sampler/` 的 `reg_cuda`（`CorrBlockFast1D`）和 `alt_cuda`。
- **多尺度循环更新与极线约束（`core/update.py`、`core/raft_stereo.py`）**：`BasicMultiUpdateBlock` 结合 `BasicMotionEncoder` 与三级 `ConvGRU`（支持 `--slow_fast_gru` 提高低分辨率层迭代频次）预测 `delta_flow` 与凸组合上采样权重 `mask`；`RAFTStereo.forward` 每次迭代显式置零垂直分量（`delta_flow[:, 1] = 0.0`），确保视差更新严格沿水平极线推进，最后输出单通道水平视差（`flow_up[:, :1]`）。
- **推理、评测与训练脚本**：`demo.py` 使用 `InputPadder(..., divis_by=32)` 对齐尺寸后推理并保存视差图与 `.npy` 数组；`evaluate_stereo.py` 支持 `eth3d`、`kitti`、`things` 与 `middlebury_{F,H,Q}`；`train_stereo.py` 采用指数加权 `sequence_loss`（L1 损失）与 `OneCycleLR` 训练。

### 项目流程

```mermaid
flowchart LR
    Pair["校正双目图像 (image1, image2)<br/>InputPadder (32 倍数填充)"] --> Enc["BasicEncoder + MultiBasicEncoder<br/>提取匹配特征与多尺度上下文"]
    Enc --> Corr["CorrBlock1D / Fast1D / Alt<br/>构建 1D 极线相关体金字塔"]
    Corr --> Loop["BasicMultiUpdateBlock (iters 次)<br/>多级 ConvGRU 更新 + 置零垂直分量"]
    Loop --> Up["凸组合上采样 upsample_flow<br/>输出单通道视差图 (.npy / .png)"]
```

## 源码运行时序图

以下基于 `demo.py` 与 `core/raft_stereo.py` 展示双目视差推理的关键调用链：

```mermaid
sequenceDiagram
    autonumber
    participant CLI as "python demo.py"
    participant Net as "RAFTStereo (core/raft_stereo.py)"
    participant Enc as "MultiBasicEncoder & BasicEncoder"
    participant Corr as "CorrBlock1D / CorrBlockFast1D"
    participant Upd as "BasicMultiUpdateBlock"

    CLI->>Net: "构建 RAFTStereo(args) 并 load_state_dict(restore_ckpt)"
    loop 遍历匹配后的左右目图像对
        CLI->>CLI: "InputPadder(divis_by=32).pad(image1, image2)"
        CLI->>Net: "model(image1, image2, iters=valid_iters, test_mode=True)"
        Net->>Enc: "提取 cnet_list 与双目特征 fmap1, fmap2"
        Net->>Corr: "构建 1D 相关体金字塔 corr_fn"
        loop itr in range(iters)
            Net->>Corr: "corr = corr_fn(coords1) 采样极线局部相关性"
            Net->>Upd: "update_block(net_list, inp_list, corr, flow)"
            Upd-->>Net: "返回更新的 net_list, up_mask, delta_flow"
            Net->>Net: "强制 delta_flow[:, 1] = 0.0 并累加 coords1"
        end
        Net->>Net: "末轮执行 upsample_flow(..., up_mask) 取 flow_up[:, :1]"
        Net-->>CLI: "返回视差预测，unpad 后存 .png / .npy"
    end
```

图依据：`demo.py`（`demo`）、`core/raft_stereo.py`（`RAFTStereo`）、`core/corr.py`（`CorrBlock1D`）与 `core/update.py`（`BasicMultiUpdateBlock`）。

## 工程实践

- **模型配置与检查点严格对应**：不同预训练权重对应不同的 `--n_downsample`、`--n_gru_layers`、`--shared_backbone`、`--context_norm` 与 `--corr_implementation`；例如 `raftstereo-realtime.pth` 必须配 `--shared_backbone --n_downsample 3 --n_gru_layers 2 --slow_fast_gru --valid_iters 7`，`iraftstereo_rvc.pth` 须加 `--context_norm instance`。
- **视差到米制深度转换**：模型仅输出像素单位视差（在代码中以负 x 方向光流表示，故 `demo.py` 取 `-flow_up` 绘图）；转米制深度时需结合焦距（像素单位）、双目基线和主点水平偏移 $(c_{x1}-c_{x0})$。
- **可选 CUDA 扩展编译**：使用 `--corr_implementation reg_cuda` 前须进入 `sampler/` 执行 `python setup.py install`；若显存受限（如高分辨率 Middlebury 全尺寸图像），readme 建议改用 `--corr_implementation alt`；另外 `demo.py` 默认写死 `DEVICE = 'cuda'` 且使用 `DataParallel(..., device_ids=[0])` 包装加载检查点。

## 局限

- 本页基于提交 `6e93ed2` 的静态源码与 README 核对，未下载预训练模型、未编译 `corr_sampler` 或在双目数据集上实测 FPS 与 EPE。
- 仓库遵循 MIT 协议开源，但 `demo.py` 与 `evaluate_stereo.py` 依赖极线已校正的左右图，遇到未校正双目或存在垂直视差的相机标定误差时，`delta_flow[:, 1] = 0.0` 假设会导致匹配性能下降。

## 关联页面

- [robot-visual-perception](../methods/robot-visual-perception.md)
- [visual-representation-learning](../methods/visual-representation-learning.md)

## 参考来源

- [上游 GitHub](https://github.com/princeton-vl/RAFT-Stereo)
- [核对的 README](https://github.com/princeton-vl/RAFT-Stereo/blob/6e93ed2169bd858dbb43033988563f3b0bb49506/README.md)
- [core/raft_stereo.py](https://github.com/princeton-vl/RAFT-Stereo/blob/6e93ed2169bd858dbb43033988563f3b0bb49506/core/raft_stereo.py)
- [demo.py](https://github.com/princeton-vl/RAFT-Stereo/blob/6e93ed2169bd858dbb43033988563f3b0bb49506/demo.py)
- [train_stereo.py](https://github.com/princeton-vl/RAFT-Stereo/blob/6e93ed2169bd858dbb43033988563f3b0bb49506/train_stereo.py)
- [档案与版本信息](../../sources/repos/repo-princeton-vl-raft-stereo.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
