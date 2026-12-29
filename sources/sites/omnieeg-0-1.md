# OmniEEG-0.1 官方技术说明与评测页

- **类型：** site
- **机构：** Omni-Intel
- **项目页：** <https://omni-intel.cn/omnieeg-0.1>
- **代码：** <https://github.com/Omni-Intel/OmniEEG-0.1>
- **模型：** <https://huggingface.co/omni-intel/OmniEEG-0.1>
- **核对日期：** 2026-12-29
- **核对范围：** 官方主页 HTTP GET 取得 688,749 B HTML；正文 Results、Benchmark catalog、六个录制/拟合 demos、Methods（shared source space、5-band loss、mask、input signals、pretraining）、EEG collection、embedding 表征、Scaling study、Outlook；嵌入 boards / atlas-data JSON、scaling JS 的图例及数据。未逐帧播放媒体或独立运行训练；暂无独立 OmniEEG-0.1 论文 DOI/arXiv（OmniEEG-Bench 是独立评测论文）。
- **通读：** 已完成

## 核心信息与证据

- 830 个数据条目、五域、91,409 h EEG collection（1–260 导），不等于已确认全部用于预训练；作者称整数据集排除下游微调/评测来源。个别记录时长在 UI 向上取整，合计用未舍入值；未取得真实逐数据集 train manifest、划分及许可。
- 以不同电极对同一模板脑区的敏感度为共享空间位置编码，不是把 EEG 逆解成 166 ROI 实时激活。公开 encoder 仍按原始每导×0.5 s patch token 输出。
- 官网说明频率域训练目标：对 5 个频段分别标准化 log power，让五项各占频率损失 20%，mask 部分脑电后从可见段预测完整信号频带功率；低频高功率 1/f 造成原始误差失衡。官网 scaling 图注另写特定 scale 实验的 validation loss 为 waveform MAE + 6 个频带合并 MSE，不能将两个描述强行视为完全相同配方；完整预训练代码与损失未发布。
- 冻结编码器，只训练 readout。以下为官方 HTML 内嵌 boards JSON 把 rank 逐项算术平均（逐模型复算与 mean 字段一致；不是 Meta 官方 normalized score）：

| 作者站点表（revision） | 读出 | 共同任务 | 模型数 | OmniEEG 平均名次 | 榜内位次 |
|---|---|---:|---:|---:|---:|
| NeuralBench (1192) | Flatten + linear | 33 | 10 | 2.1212 | 1 |
| NeuralBench (1192) | Attentive pooling | 33 | 9 | 3.0000 | 3 |
| OmniEEG-Bench (2001) | Flatten + linear | 42 | 12 | 3.1190 | 1 |
| OmniEEG-Bench (2001) | Attentive pooling | 41 | 11 | 3.3415 | 1 |

站点 NeuralBench 矩阵仍含 depression_diagnosis 与 Top-5 acc 等字段，而 Meta [正式 v2 paper A.1.10](https://arxiv.org/abs/2612.34411v1) 移除了对应任务并改用 retrieval AUC，因此官网目录声称 v2 与实际矩阵字段不应混同；本表按原样标明自报 revision，不可直接对照 Meta AP-FT 35 EEG task 综合分。OmniEEG-Bench 原版 54 datasets、58 tasks，是另一论文；站点共同任务子集与 benchmark 全量不同。

- 视觉 demo：THINGS-EEG2，200 候选概念且同受试者对同图多次重复 EEG 平均后，微调模型检索 Top-1 70.00%、Top-5 92.50%，不等于图像重建像素精度/未知概念解码，更不是读取任意思想；图像是由检索概念引导的已保存生成示例。
- 读书实验 17/21 有明确偏好者选择 EEG+gaze（81%），为偏好比例，不是 detecting help needs 的分类准确率；睡眠、癫痫、情绪、驾驶为原有录制/拟合回放，部分页面可视化为示意，不是自主在线连续监测生理可靠性或临床许可。
- 表征演示比较 16 人随机分两组，每人 32 段（512）、四检查点，在 PCA 128 维不白化空间，归一化 Wasserstein-1 距离跌 8.38%，但 raw 距离增 7.68%，整体 spread 增 17.53%；单次分组不能证明跨被试泛化或消除身份。
- scaling 数据 5 档样本配比（固定约 85M encoder）和多档宽度，TUEV、SEED B-ACC 选中检查点并非均严格单调。不能把该交互图作为 282M 模型完整训练日志或统一 scaling law 的严格证据。

## 对 wiki 的映射

- [OmniEEG-0.1](../../wiki/entities/omnieeg-0-1.md)
