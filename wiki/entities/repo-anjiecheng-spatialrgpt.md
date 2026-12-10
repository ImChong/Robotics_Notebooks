---
type: entity
status: complete
project_id: repo-anjiecheng-spatialrgpt
updated: '2026-12-10'
tags:
- repo
- github
summary: AnjieCheng/SpatialRGPT 的独立仓库级详情；NeurIPS 2024 区域级 2D/3D 空间推理视觉语言模型（VLM），含基于 VILA 的训练框架、RGB+Depth 区域特征提取、数据合成管线与 SpatialRGPT-Bench 评测代码。
code: https://github.com/AnjieCheng/SpatialRGPT
repository_owner: AnjieCheng
original:
- ../../sources/repos/repo-anjiecheng-spatialrgpt.md
sources:
- ../../sources/repos/repo-anjiecheng-spatialrgpt.md
related:
- ../methods/robot-visual-perception.md
- ../methods/visual-representation-learning.md
---

# SpatialRGPT 仓库详情 | AnjieCheng/SpatialRGPT

## 一句话定义

`AnjieCheng/SpatialRGPT` 是 NeurIPS 2024 论文 *SpatialRGPT: Grounded Spatial Reasoning in Vision Language Models* 的官方开源实现，在 VILA/LLaVA 多模态架构上引入基于掩码池化的 RGB 与深度区域特征提取器，使视觉语言模型能够结合任意边界框或分割掩码回答 2D/3D 空间关系问题。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| VLM | Vision-Language Model | 视觉-语言模型，该仓库面向空间推理任务改造的基础模型形态 |
| SAM | Segment Anything Model | 分割模型（此处使用 SAM-HQ），在演示中将用户框选转换为区域掩码 |
| DPO | Direct Preference Optimization | 直接偏好优化，`llava/train/train.py` 支持的可选对齐训练模式 |
| SFT | Supervised Fine-Tuning | 监督微调，对应三阶段训练脚本中的最终指令微调阶段 |

## 为什么重要

通用视觉语言模型擅长全局语义理解，但缺乏对指定物体区域（Region）之间精确度量距离、相对方位与三维尺度关系的推理能力。SpatialRGPT 给出了完整的技术闭环：除基于 RGB 与单目深度插件（`RegionExtractor`）的模型代码外，还开源了从单目图像重建 3D 场景图并生成问答的 `dataset_pipeline/`、对应数据集 `OpenSpatialDataset` 与评测基准 `SpatialRGPT-Bench`，可作为机器人开放世界空间理解与目标关系推理的直接参考底座。

## 核心机制与资料入口

仓库围绕模型训练、数据合成、交互演示与基准评测四个子系统组织：

1. **区域级 RGB + 深度特征融合（`llava/model/region_extractor/base_extractor.py`）**：`RegionExtractor` 支持 `regiongpt` 模式，先通过 `feature_refinement_module`（`deconv2x` 反卷积 + `LayerNorm2d`）上采样视觉特征图，再用 `MaskPooling` 按输入二值掩码对图像特征和深度图特征分别池化，经 `rgb_projector` 与 `depth_projector` 投影至语言模型隐藏维度，对应文本中的 `<mask> <depth>` 占位符。
2. **三阶段训练与多骨干支持（`llava/train/train.py`、`train_mem.py`）**：基于 VILA 训练流程，提供 `sheared_3b`、`llama2_7b`、`llama3_8b` 三类配置脚本（`1_mm_align.sh` 多模态对齐、`2_pretrain.sh` 预训练、`3_sft.sh` 监督微调）。`train_mem.py` 在调用 `train()` 前对 `transformers` 归一化与 `accelerate` 采样器打补丁，并支持 DeepSpeed ZeRO、LoRA/QLoRA、序列并行与 DPO。
3. **3D 场景图与空间问答合成（`dataset_pipeline/`）**：`run_template_facts.py` 与 `run_template_qa.py` 串联 `SegmentImage`（分割与开放词表检测）、`PointCloudReconstruction`（2D 抬升至 3D 包围盒）、`CaptionImage` 与 `PromptGenerator` 生成空间关系事实；`run_llm.py` 启动 `sglang` 服务端调用 `Meta-Llama-3.1-70B-Instruct` 将模板事实改写为自然语言 QA，并校验 `<regionX>` 标记一致性。
4. **评测与 Gradio 演示（`llava/eval/`、`demo/`）**：`scripts/srgpt/eval/srgpt_bench.sh` 按多卡切分调用 `llava.eval.eval_spatial`（加载 `Depth-Anything` 预测深度图并执行生成），随后用 `evaluate_spatial_with_gpt4.py` 评分；`demo/gradio_web_server_multi.py` 提供框选 + SAM-HQ 分割 + Depth-Anything 深度估计 + SpatialRGPT 多轮对话界面。

### 项目数据与模块流程

```mermaid
flowchart LR
    A["输入图像与框/掩码"] --> B["SAM-HQ / Mask 编码"]
    A --> C["Depth-Anything 深度估计"]
    B --> D["RegionExtractor (MaskPooling)"]
    C --> D
    D --> E["RGB & Depth Projector"]
    E --> F["VILA LLM 骨干推理 (Llama / Mistral / Gemma)"]
    G["dataset_pipeline (3D 重建 + SGLang 改写)"] --> H["三阶段训练 (train_mem.py)"]
    H --> F
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant User as "用户 / 评测脚本 (srgpt_bench.sh)"
    participant Runner as "gradio_web_server_multi.py / eval_spatial.py"
    participant Depth as "DepthAnything (vitl)"
    participant Vision as "VisionTower + RegionExtractor"
    participant LLM as "VILA LLM (model.generate)"
    User->>Runner: 传入图像、边界框/RLE掩码与含 region/mask 提问
    opt 交互演示启用 SAM 分割
        Runner->>Runner: "segment_using_boxes() 生成二值 seg_masks"
    end
    Runner->>Depth: "get_depth_map() 推理单目相对深度图"
    Depth-->>Runner: 返回 3 通道灰度深度图
    Runner->>Vision: 预处理 images、depths 与 masks 并提取特征
    Vision->>Vision: "MaskPooling + rgb_projector / depth_projector"
    Vision-->>LLM: 拼接图像、区域掩码与深度嵌入向量
    LLM-->>Runner: 自回归生成空间推理文本 (output_ids)
    Runner-->>User: 重映射区域编号并返回问答结果或写入 JSONL
```

> 图依据：本时序图依据 `demo/gradio_web_server_multi.py`、`llava/eval/eval_spatial.py` 与 `llava/model/region_extractor/base_extractor.py` 中实际函数调用链绘制。

## 工程实践

- **训练与演示环境隔离**：`README.md` 明确指出训练环境（`pyproject.toml` 锁定 `gradio==3.35.2`、`pydantic<2,>=1`、`torch==2.3.0`、`transformers==4.37.2`）与 Gradio 演示环境（`gradio==4.27`、`deepspeed==0.13.0`、`detectron2`）存在 `pydantic` 版本冲突，需通过 `./environment_setup.sh srgpt` 与 `./environment_setup.sh srgpt-demo` 分别建立 conda 环境。
- **外部权重与路径变量**：运行推理与 SpatialRGPT-Bench 评测前需手动克隆 `Depth-Anything`、下载 `depth_anything_vitl14.pth` 及 `sam_hq_vit_h.pth`，并正确导出 `DEPTH_ANYTHING_PATH` 与 `SAM_CKPT_PATH`；模型类型需与 `--conv-mode` 匹配（例如 `llama3_8b` 对应 `llama_3`）。
- **数据集合成依赖维护提醒**：`README.md` 提示 `dataset_pipeline/` 中的依赖包已迁移至较新版本，直接运行合成管线可能出现兼容性报错。

## 局限

本页基于提交 `16715d4f1419` 的源码与配置文件静态核对，未实际安装环境、下载模型权重、运行三阶段训练、Gradio 演示或 SpatialRGPT-Bench 评测脚本。虽然代码仓库根级与 README 声明 Apache-2.0 许可，但实际使用时仍需单独核对所依赖骨干 LLM、Depth-Anything、SAM-HQ 及 OpenImages/Omni3D 数据集的附加许可与商用限制。

## 关联页面

- [robot-visual-perception](../methods/robot-visual-perception.md)
- [visual-representation-learning](../methods/visual-representation-learning.md)

## 参考来源

- [上游 GitHub](https://github.com/AnjieCheng/SpatialRGPT)
- [核对的 README](https://github.com/AnjieCheng/SpatialRGPT/blob/16715d4f1419997da18926c6ce574802d1eb3a37/README.md)
- [区域特征提取器实现](https://github.com/AnjieCheng/SpatialRGPT/blob/16715d4f1419997da18926c6ce574802d1eb3a37/llava/model/region_extractor/base_extractor.py)
- [训练入口 train.py](https://github.com/AnjieCheng/SpatialRGPT/blob/16715d4f1419997da18926c6ce574802d1eb3a37/llava/train/train.py)
- [空间基准评测脚本 eval_spatial.py](https://github.com/AnjieCheng/SpatialRGPT/blob/16715d4f1419997da18926c6ce574802d1eb3a37/llava/eval/eval_spatial.py)
- [Gradio 演示入口](https://github.com/AnjieCheng/SpatialRGPT/blob/16715d4f1419997da18926c6ce574802d1eb3a37/demo/gradio_web_server_multi.py)
- [档案与版本信息](../../sources/repos/repo-anjiecheng-spatialrgpt.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
