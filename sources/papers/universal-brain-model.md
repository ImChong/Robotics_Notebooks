# Universal Brain Model: scaling a single architecture across recording devices

- **类型：** paper
- **团队：** Meta FAIR Brain & AI 团队及合作者
- **作者：** Hubert Banville、Stéphane d’Ascoli、Simon Dahan、Julien Gadonneix、Bruno Aristimunha（共同贡献）等；完整作者与署名见报告首页。
- **原文：** [官方固定版本 PDF](https://github.com/facebookresearch/universal-brain/blob/8bb91c7dfe6336eb3839436aee4568d4b9bad0ed/paper/universal_brain_model.pdf)，59 页；2026-12-09 随仓发布。2026-12-21 发布正式 [arXiv:2612.34411v1](https://arxiv.org/abs/2612.34411v1)（[PDF](https://arxiv.org/pdf/2612.34411v1)、[HTML](https://arxiv.org/html/2612.34411v1)），59 页；正式标题据此修正。
- **项目页：** https://aidemos.atmeta.com/universal-brain/
- **官方仓：** https://github.com/facebookresearch/universal-brain/tree/8bb91c7dfe6336eb3839436aee4568d4b9bad0ed
- **核对日期：** 2026-12-29（更新）
- **核对范围：** 正式 v1 59 页 PDF 文本与 HTML 正文 §§1–4、Appendix A.1–A.6、B.1–B.7、C.1–C.2，含模型卡、公式、主要图表/图注、协议、消融与限制；文献列表未逐一通读引用论文。此前仓内技术报告已归档。未独立复现、未下载权重或参与者数据。
- **通读：** 已完成

## 核心摘录

1. 训练数据为 526 项研究的 113.1k 小时记录，38.1k 按研究计数；设备前端不同，编码器共享。 对 wiki 的映射：[核心机制](../../wiki/entities/paper-universal-brain-model.md#核心机制)。
2. 论文 large 在全量微调后五个设备综合分榜第一，73% 的 132 个任务与设备组合跻身前三。设备综合分不是通用准确率。 对 wiki 的映射：[评测与证据](../../wiki/entities/paper-universal-brain-model.md#评测与证据)。
3. 公开 v0.1 权重是获准释放研究子集上的四个较小型号，不是论文运行。代码 MIT，权重 CC BY-NC 4.0，数据各自适用上游条款。 对 wiki 的映射：[工程实践](../../wiki/entities/paper-universal-brain-model.md#工程实践)。


## 正式 arXiv 版本复核

- Table S5–S6：论文主模型 308M encoder/354M 含全部输入投影，批量 1,024 windows、396k steps，8 H100 的约 73 小时/590 GPU-hours；五种尺寸 scaling 对照是 90k steps，不等同主榜。113.1k h、526 研究、38.1k 按研究计数：iEEG 61.1k h、EEG 42.3k、fMRI 6.5k、MEG 1.6k、fNIRS 1.5k。公开四种检查点是另一可释放子集（各模型卡为 61k h）。
- A.1：99 primary datasets，74 distinct tasks、132 task/device pairs，额外 Signal 五任务不计分；AP-FT 主要策略，固定拆分、三种子，任务 metric 与类别聚合归一化。v2 EEG 35 scored tasks，不能与 v1 或其他项目自报 mean rank 混比。95 个 task/device pair 排除整个数据集，37 个只保留测试/验证。
- B.2/B.5：预训练比从零学平均 +10.4 分，额外预测刺激特征 +1.6 分，五设备联合 +1.0 分；同步联合输入仅在三个数据集之一优于单设备。B.4 降质主要在共同 train/test，不是直接部署抗故障。B.7/C：分组、时间顺序、采集点、通道池化与医疗样本规模限制解读。
- A.5 主榜综合分 EEG 46.9、MEG 38.5、iEEG 43.5、fMRI 52.9、fNIRS 36.1（不同设备任务，不能横比）。
