# OmniEEG-Bench: A Standardized Evaluation Benchmark for EEG Foundation Models

- **原文：** [arXiv:2606.00815v1](https://arxiv.org/abs/2606.00815v1) · [PDF](https://arxiv.org/pdf/2606.00815v1)
- **作者：** Ziling Lu、Zongsheng Li、Xinke Shen、Kexin Lou 等，Chen Wei / Quanying Liu 通讯作者
- **机构：** 南方科技大学（SUSTech）、香港中文大学（深圳）（CUHK-Shenzhen）、Omni-Intelligence、深圳 Loop Area Institute
- **日期：** 2026-05-30
- **代码：** https://github.com/ncclab-sustech/omni-eegbench
- **核对范围：** 28 页 v1，正文 §1–6、影响声明、附录 A–K（58 项任务清单、窗口、10 模型、40 样本稳定性实验、FFT/LP、预处理、详细评测与回归）；逐页核表及图注。代码见独立归档。评测数值为作者报告；未复现。
- **通读：** 已完成
- **核验日期：** 2026-12-29

## 核查摘要

54 个 EEG 数据集、58 个分类任务、六类能力；LP 冻结 backbone，主榜优先跨受试者划分（8:1:1；Longitudinal test-retest 特例 pooled multi-subject），多受试者跨 trial；LP 每受试者每类最多 40 样本。CS/WS 3 个种子，zero/few shot 和 mask 5 个种子。zero-shot 采用测试嵌入与**带标签的验证集**余弦最近邻，不是完全无标签；few-shot 训练比例 2/5/10/30%；通道置零 20/40/60/80%。附录 I 通用 0.1–75Hz 带通与 50/60Hz notch，按模型重采样 200/250/256Hz，1–30s 非重叠窗口。

主榜 LP BrainOmni、CBraMod、REVE；§4.1 FFT CBraMod/LaBraM/FEMBA 平均 rank 4.51/4.88/5.42，但附录 E 列 LaBraM、NeuroLM、FEMBA，不强行消解。Multi-subject LP CBraMod/REVE/BrainOmni 2.76/3.25/4.36。图7跨任务 Spearman 中位数：数据集数量 −0.27、模型大小 −0.21、发表年 −0.40，训练小时 −0.08、受试者数 −0.10。相关而非随机因果控制；附表排除冠以 PT 的已预训练数据；不同通道兼容范围也影响名次。表5的外骨骼 walk/stop LP 最佳 0.523，非闭环实际控制成功率；回归附录 K 的多数 R² 接近零或负。任务和硬件/使用人群有限，真实通道噪声未建模，未比较 PEFT。附录表5–8 核对分类均衡准确率及 SEED-VIG 连续回归。

- [知识页](../../wiki/entities/paper-omnieeg-bench.md)
