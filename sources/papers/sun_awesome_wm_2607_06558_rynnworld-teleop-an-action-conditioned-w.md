# RynnWorld-Teleop: An Action-Conditioned World Model for Digital Teleoperation

> 来源归档（sun254667 Awesome 策展索引级）

- **列表：** [Awesome World Models](https://github.com/sun254667/awesome-world-models)
- **分组：** 812 Manipulation
- **编号：** 332/571
- **入库日期：** 2026-08-10
- **通读：** 已完成
- **核对范围：** 已核对 `arXiv:2607.06558v3` 论文全文、官方仓库 `alibaba-damo-academy/RynnWorld-Teleop @ e0f4780`（`finetune.py`、`inference_user.py`、`inference_streaming.py`、`core/streaming/train_distill.py`、`core/streaming/streaming_generate_block_v2.py`）与 HF 模型 `Alibaba-DAMO-Academy/RynnWorld-Teleop` / `RynnWorld-Teleop-Causal`。
- **arXiv：** 2607.06558
- **提交日：** 2026-07-07
- **出处：** arXiv 2026
- **论文：** <https://arxiv.org/abs/2607.06558>
- **代码：** <https://github.com/alibaba-damo-academy/RynnWorld-Teleop>
- **项目页：** <https://alibaba-damo-academy.github.io/RynnWorld-Teleop.github.io>
- **开源核查（2026-12-11）：** 已开源（Apache-2.0，`LICENSE` 存在）：包含 Stage 0 预训练、Stage 1 LoRA/SFT、Stage 2 MSE+DMD 蒸馏训练、非流式及 FP8/compile 流式推理、8 个 `example/` 测试样例与 HF/ModelScope 权重；依赖另行下载 `Wan2.2-TI2V-5B-Diffusers` 底座权重，下游真机策略微调与硬件遥操作栈不在本仓库。
- **Highlights（清单）：** Action-conditioned world model for digital teleoperation.
- **沉淀到 wiki：** [`wiki/entities/paper-sa-2607-06558-rynnworld-teleop-an-action-conditioned-world-mod.md`](../../wiki/entities/paper-sa-2607-06558-rynnworld-teleop-an-action-conditioned-world-mod.md)

---

## 开源边界（步骤 2.5）

| 已发布 | 备注 |
|--------|------|
| 清单条目元数据 | 本 source 为策展摘录，非全文转存 |
| 代码/权重 | 以项目页 / GitHub 实际链接为准；清单标注见上 |

## 对 wiki 的映射

- 实体页：[`wiki/entities/paper-sa-2607-06558-rynnworld-teleop-an-action-conditioned-world-mod.md`](../../wiki/entities/paper-sa-2607-06558-rynnworld-teleop-an-action-conditioned-world-mod.md)
- 列表实体：[`wiki/entities/awesome-world-models.md`](../../wiki/entities/awesome-world-models.md)
