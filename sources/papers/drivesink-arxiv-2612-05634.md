# DriveSink: Visual Token Compression with Attention-Sink Compensation for Driving MLLMs

- **原文：** <https://arxiv.org/pdf/2612.05634v1>
- **摘要：** <https://arxiv.org/abs/2612.05634>
- **作者：** Qianlong Yang、Xiaozhen Qiao、Ziheng Jiao、Yanlun Peng、Qian Zhou、Hongyuan Zhang、Xianda Guo
- **机构：** 长城汽车、中国科学技术大学、武汉大学、香港大学、上海人工智能实验室
- **发表：** 2026-12-03，作者标注 AAAI 2027 accepted
- **通读：** 已完成
- **核对范围：** arXiv v1 12页（正文、算法1、公式1–18、表1–10、图1–4、参考文献及附录）。作者论文代码链接 <https://github.com/msls38/DriveSink> 截至2026-12-30 GitHub网页和API均404；不作为有效代码入口，无独立训练或推理验证。
- **入库日期：** 2026-12-30

## 方法

DriveMM视觉编码器SigLIP及Llama3.1-8B骨干不训练，在第4解码层从视角-帧组QK归一化的头平均乘视觉隐藏态范数，与同一视角跨帧均值原型点积的正值共同打分。全局Top ceil(Nr)补集 z-score、温度softmax加权聚合；摘要归一化并乘BOS原L2范数与λ=.4，作残差注入。压缩分支从完整集合独立用分数加权余弦差异贪心最大最小、按每视角ceil(Nc r)选择；kview∈[k,k+C−1]。两集合不必互为补集；文本及非视觉特殊Token不裁剪，非完整模型的token/FLOPs同比。

## 实验

4 H20；名义保留25/20/15/10%。表1 Vanilla 与10% 分别为 DriveLMM-o1 Overall38.63/41.40、LingoJudge70.6/66.4、NuInstruct Avg30.85/28.20、STSBench42.53/42.43；NuInstruct组合(Accuracy+mAP+BLEU−MAE)/4；DriveLMM-o1 GPT-5.4 mini判分，Missing25.14低于26.73。STSBench42.43/42.53=99.765%。表2 10%对MVPruner DriveLMM-o1 +2.21、STSBench +1.13。表3 NuInstruct预填充吞吐3.19、解码1.42、FLOPs比4.51；STSBench3.17/1.02/4.20；PACT预填充最高5.92/5.88但准确度较低。无Sink分数27.96/41.61，添加Sink为28.20/42.43，吞吐差异较小且非零。表4 Sink在25% STSBench导致43.36→42.74，20% NuInstruct29.05→28.92；表5范数/点积两项在25% STSBench42.74，去范数41.71、cosine42.22、均去41.40。图4强度过强在STSBench损害效果。表8层位：第2层弱，第6层10% STSBench43.15，第10层NuInstruct28.92；第4层默认权衡。表9 BOS+1 在NuInstruct10%28.30高于BOS28.20。表10 100%保留且只注入，Top-K池化预算25%，STSBench42.95、LingoQA71.80。作者报告吞吐和评分，不是端到端时延/闭环安全；未报告τ具体默认、模型实际部署，原始代码未获取。

- [STSBench 对照原文](stsbench-neurips-2025.md)
