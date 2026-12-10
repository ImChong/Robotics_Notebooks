---
type: entity
status: complete
project_id: repo-yformer-efficientsam
updated: '2026-12-10'
tags:
- repo
- github
summary: yformer/EfficientSAM 的仓库级技术解析；记录其 ViT-Tiny/ViT-Small 轻量图像编码器、PyTorch/ONNX 推理入口及端侧与机器人感知集成方式。
code: https://github.com/yformer/EfficientSAM
repository_owner: yformer
original:
- ../../sources/repos/repo-yformer-efficientsam.md
sources:
- ../../sources/repos/repo-yformer-efficientsam.md
related:
- ../methods/robot-visual-perception.md
- ../methods/visual-representation-learning.md
---

# EfficientSAM 仓库详情 | yformer/EfficientSAM

## 一句话定义

`yformer/EfficientSAM` 是采用 Apache-2.0 协议开源的轻量级可提示分割模型 EfficientSAM 官方仓库，通过 ViT-Tiny/ViT-Small 骨干大幅降低原始 SAM 的图像编码器计算开销，并提供 PyTorch、TorchScript 与分离式 ONNX 推理实现。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| SAM | Segment Anything Model | 基于点/框提示生成任意目标掩码的基础视觉分割范式 |
| ViT | Vision Transformer | `ImageEncoderViT` 采用的图像编码器架构（提供 ViT-Tiny 与 ViT-Small 两档配置） |
| IoU | Intersection over Union | 模型解码器与掩码一起输出的候选掩码置信度预测得分 `predicted_iou` |
| ONNX | Open Neural Network Exchange | `EfficientSAM_onnx_example.py` 用于无 PyTorch 运行时推理的开放模型格式 |

## 为什么重要

原版 SAM 的 ViT-H 图像编码器参数量庞大，难以满足机器人抓取前在线目标分割、标注工具交互以及边缘算力受限设备的低延迟需求。`EfficientSAM` 通过 SAMI 掩码图像预训练使极轻量的 ViT-Tiny/ViT-Small 编码器逼近 SAM 的零样本分割表现，且仓库直接提供预导出的 TorchScript 与分离式 `encoder.onnx`/`decoder.onnx`（已被 Labelme 与 Grounded-SAM 等生态集成），支持一次编码图像后对多组点/框提示高频解码掩码。

## 核心机制与资料入口

核对 `README.md`、`setup.py`、`EfficientSAM_example.py`、`EfficientSAM_onnx_example.py` 与 `efficient_sam/` 核心源码，模块结构如下：

1. **模型构建与骨干配置（`efficient_sam/build_efficient_sam.py` & `efficient_sam.py`）**：`build_efficient_sam_vitt()` 加载 `weights/efficient_sam_vitt.pt` 构建 `encoder_patch_embed_dim=192, encoder_num_heads=3` 的 ViT-Tiny 版本；`build_efficient_sam_vits()` 加载 `weights/efficient_sam_vits.pt` 构建 `384` 维、`6` 头的 ViT-Small 版本。`EfficientSam` 内部统一封装 `ImageEncoderViT`、`PromptEncoder`、`TwoWayTransformer` 与 `MaskDecoder`。
2. **PyTorch 推理入口（`EfficientSAM_example.py`）**：脚本先解压 `weights/efficient_sam_vits.pt.zip`，构建 `efficientsam_ti` 与 `efficientsam_s` 两个模型，输入图像张量 `[1, 3, H, W]`、点坐标 `input_points` 与前景标签 `input_labels`，前向输出 `predicted_logits` 与 `predicted_iou`，按 IoU 降序排序后取首张掩码阈值化保存。
3. **ONNX 分离式推理与导出（`EfficientSAM_onnx_example.py`、`export_to_onnx.py`、`export_to_torchscript.py`）**：默认分支先运行 `weights/efficient_sam_vitt_encoder.onnx` 提取 `image_embeddings`，再将特征图与提示点坐标、原图尺寸 `orig_im_size` 送入 `weights/efficient_sam_vitt_decoder.onnx` 输出分割 logits（也支持单文件一体化 `efficient_sam_vitt.onnx` 分支）。

### 项目流程

```mermaid
flowchart LR
    A["输入 RGB 图像与点/框提示"] --> B["ImageEncoderViT (ViT-Tiny / ViT-Small) 提取图像特征"]
    A --> C["PromptEncoder 编码点坐标与前景/背景标签"]
    B --> D["MaskDecoder (TwoWayTransformer) 解码多候选掩码"]
    C --> D
    D --> E["按 predicted_iou 排序并阈值化生成目标掩码"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant PyDemo as "EfficientSAM_example.py"
    participant OnnxDemo as "EfficientSAM_onnx_example.py"
    participant Model as "EfficientSam (efficient_sam.py)"
    participant ORT as "onnxruntime.InferenceSession"

    alt PyTorch 推理路径
        PyDemo->>Model: build_efficient_sam_vitt() / build_efficient_sam_vits()
        PyDemo->>Model: forward(image_tensor, input_points, input_labels)
        Model-->>PyDemo: 返回 predicted_logits 与 predicted_iou
        PyDemo->>PyDemo: torch.argsort(predicted_iou) 取最优掩码保存
    else 分离式 ONNX 推理路径
        OnnxDemo->>ORT: 加载 efficient_sam_vitt_encoder.onnx
        ORT-->>OnnxDemo: 输出 image_embeddings
        OnnxDemo->>ORT: 加载 efficient_sam_vitt_decoder.onnx 传入 embeddings + 点提示 + orig_im_size
        ORT-->>OnnxDemo: 返回 predicted_logits 并生成二值掩码
    end
```

图依据：`EfficientSAM_example.py`、`EfficientSAM_onnx_example.py`、`efficient_sam/build_efficient_sam.py` 与 `efficient_sam/efficient_sam.py`。

## 工程实践

- **权重解压与环境安装**：`EfficientSAM-S` 权重以压缩包 `weights/efficient_sam_vits.pt.zip` 随仓存放，调用 `build_efficient_sam_vits()` 前需先解压（`EfficientSAM_example.py` 内置了解压步骤）；基础 `setup.py` `install_requires` 为空，使用 ONNX 示例需手动安装 `onnxruntime`、`imgviz` 或按 `pip install -e ".[all]"` 安装附加依赖。
- **机器人集成选型与下游演进**：在机器人视觉抓取或交互场景下，优先采用 `encoder.onnx` + `decoder.onnx` 分离部署以复用单帧图像特征；若需视频连续目标分割与跟踪，README 建议关注作者后续发布的 `yformer/EfficientTAM`（Efficient Track Anything）。评估对比时应固定图像分辨率、权重变体（`vitt` vs `vits`）与提示点设置。

## 局限

- 本页是对固定提交 `d525f62` 的静态源码与配置文件核对，未实际运行 `EfficientSAM_example.py` 或 `EfficientSAM_onnx_example.py`，也未实测各变体在 GPU/CPU 上的推理时延与分割精度。
- 仓库以 `Apache-2.0` 协议开源（源码头部保留 Meta Platforms 版权声明，ONNX 示例标注集成自 `labelmeai/efficient-sam`）。

## 关联页面

- [robot-visual-perception](../methods/robot-visual-perception.md)
- [visual-representation-learning](../methods/visual-representation-learning.md)

## 参考来源

- [上游 GitHub](https://github.com/yformer/EfficientSAM)
- [核对的 README](https://github.com/yformer/EfficientSAM/blob/d525f622e6f640acf5a0fc37c7ca1f243da5bde0/README.md)
- [EfficientSAM_example.py](https://github.com/yformer/EfficientSAM/blob/d525f622e6f640acf5a0fc37c7ca1f243da5bde0/EfficientSAM_example.py)
- [EfficientSAM_onnx_example.py](https://github.com/yformer/EfficientSAM/blob/d525f622e6f640acf5a0fc37c7ca1f243da5bde0/EfficientSAM_onnx_example.py)
- [efficient_sam/efficient_sam.py](https://github.com/yformer/EfficientSAM/blob/d525f622e6f640acf5a0fc37c7ca1f243da5bde0/efficient_sam/efficient_sam.py)
- [档案与版本信息](../../sources/repos/repo-yformer-efficientsam.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
