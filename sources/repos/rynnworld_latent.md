# RynnWorld-Latent 官方仓库

> 来源归档（repo）

- **标题：** RynnWorld-Latent: A Cross-Embodiment World Model Conditioned on Universal Latent Actions
- **类型：** repo
- **链接：** https://github.com/alibaba-damo-academy/RynnWorld-Latent
- **arXiv：** <https://arxiv.org/abs/2610.36791>
- **入库日期：** 2026-10-28
- **一句话说明：** 以三维落地潜在动作对齐人类、机器人与仿真视频，学习可控未来，并通过数字遥操作和动作迁移合成示范。
- **沉淀到 wiki：** [`wiki/entities/paper-rynnworld-latent.md`](../../wiki/entities/paper-rynnworld-latent.md)

## 开源状态

- **已开源**：仓库可达（git ls-remote）。项目页 HTTP 200。 仓库内容以 README 与 release 为准（本次仅用 `git ls-remote` 核实可达，未逐个阅读 README）。

## 2026-11-02 / 2026-12-11 核查（`@ f3ad876`）

- 仓库使用 **Apache-2.0**（含 `THIRD_PARTY_LICENSES.md` 区分 vendored `cosmos-framework` 与门控权重）；官方 README 列出推理、SFT 全参训练、目标本体后训练、bundled `rynnlam/`（仅推理与密集打标，不含 RynnLAM 训练）与 3 段示例数据。
- 模型权重 [`Alibaba-DAMO-Academy/RynnWorld-Latent`](https://huggingface.co/Alibaba-DAMO-Academy/RynnWorld-Latent) 在 HF/ModelScope 单独发布；上游底座 `Cosmos3-Edge`（3.37B）与 `Wan2.2_VAE` 需向 NVIDIA 申请 HF 门控权限后通过 `scripts/setup/download_weights.sh` 下载转换。
- 已阅读 `scripts/train.py`、`rynnworld_latent/action_conditioning.py`（`DomainAwareLinear` 双塔拆分、`frame_gate`、`frame_film`）与 `scripts/inference/rollout.py`（入口构造数据集，加载模型，逐样本生成、解码并计算 PSNR；`--dry-run` 仅校数据准备）。
- 口径差异说明：论文 v1 Table 1 统计预训练语料为 23 个数据集、5.535 亿帧（6,190 小时）；README 描述已发布权重的训练混合配方为 32 个数据集、>2.65 亿帧。
