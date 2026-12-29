# Benchmarking EEG Foundation Models at Scale: Lessons from 20,000 Evaluations

- **原文：** [arXiv:2609.32743v1](https://arxiv.org/abs/2609.32743v1) · [PDF](https://arxiv.org/pdf/2609.32743v1)
- **作者：** Zhige Chen、Shu Peng、Chengxuan Qin、Rui Liu、Rui Yang、Kay Chen Tan、Jibin Wu
- **机构：** 香港理工大学（PolyU）、利物浦大学（University of Liverpool）、西交利物浦大学（Xi'an Jiaotong-Liverpool University）
- **日期：** 2026-09-26
- **项目：** https://eeg.fm/benchmarks/
- **代码：** https://github.com/OrangeP0P/eeg-arena
- **核对范围：** 91 页 v1，正文 §1–5、公式(1)–(8)、图1–8、表1–3、附录 A–E：数据和任务、模型、预处理、各任务结果及五协议的补充图表（表4–55，包含模型–任务结果网格、数据预算、LP/FFT、精确电极与模型配置）。按页面清点并针对跨受试者/运动想象/电极配置核对数值；未逐格复算全部20,000次评测。
- **通读：** 已完成
- **核验日期：** 2026-12-29

30 个 FM 变体（非30种完全不同方法）、25 监督基线（24 DL+1传统模型）、23 数据集57任务，7 范式，超过20,000次评估。HDF5数据接口支持 WS/CS/LOSO、10–20/10–10/10–5/动态通道；同划分最佳验证 checkpoint 在测试集报告，排除直接预训练重叠与不兼容项。协议I 平均 rank 是按 BA、macro-F1、κ 的均值再排序，bipolar 和非 bipolar 分榜；Top5 count 受可测任务数影响。协议II 十模型同结构 Full-FT vs Scratch-ST，预算2/5/10/25/50/100%，最终增益均值 0.4→8.2百分点；25%以上十模型均增益。协议III 异架构/训练的参数规模无一致正关系；协议IV 固定 REVE-base 600→30,000h，WS/CS Full-FT 提升6.69/4.22百分点，参数相对位移小而输出表征变化更大（1-CKA）；协议V 任务先验通道子集，四个灵活模型对六约束模型绝对指标普遍更高，不等于随机通道缺失鲁棒性或相对下降更小。

八维应用加权非唯一总榜，含设备兼容、推理吞吐、参数经济性。全部为作者报告研究评测，不是临床诊断或机器人真机控制证据。

- [知识页](../../wiki/entities/paper-eeg-arena.md)
