# cambrian-mllm/cambrian

> 来源归档（repo）

- **URL：** <https://github.com/cambrian-mllm/cambrian>
- **核对快照：** [`539ffc3`](https://github.com/cambrian-mllm/cambrian/tree/539ffc3254bba004e5d012b65c0ad6cb308897c5)
- **开放状态：** 已开源模型定义、多视觉编码器与 SVA 连接器、TPU/FSDP 训练脚本及 `eval/` 多基准评测套件。
- **核对范围：** `README.md`、`scripts/cambrian/{pretrain_cambrian_8b.sh,finetune_cambrian_8b.sh}`、`cambrian/train/{train_mem.py,train_fsdp.py}`、`cambrian/model/cambrian_arch.py`。
- **通读：** 已完成
- **关联论文：** [cambrian_1_arxiv_2406_16860](../papers/cambrian_1_arxiv_2406_16860.md)

## 核心入口与模块

- 训练脚本入口：`scripts/cambrian/pretrain_cambrian_8b.sh`、`finetune_cambrian_8b.sh` 调用 `cambrian/train/train_tpu.py`（或 GPU 端 `train_mem.py` → `train_fsdp.train()`）。
- 多视觉编码与 SVA 融合：`cambrian/model/cambrian_arch.py` 的 `CambrianMetaForCausalLM.encode_images()` 与 `prepare_inputs_labels_for_multimodal()` 依次调用 `vision_tower_aux_list`（SigLIP / CLIP / DINOv2 / ConvNeXt），经 SVA（Spatial Vision Aggregator）与 `mm_projector` 压缩对齐后插入 LLM 序列并在采样层重复注入。
- 评测套件：`eval/eval/`（含 `cvbench` 等 20+ 基准目录）。

## 交叉链接

- [`wiki/entities/paper-cambrian-1.md`](../../wiki/entities/paper-cambrian-1.md)
