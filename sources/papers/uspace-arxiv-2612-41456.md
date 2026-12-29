# Uspace: One Native MLLM to Unify Streaming Spatial Reasoning and Reconstruction

- **论文：** [arXiv:2612.41456v1](https://arxiv.org/abs/2612.41456v1) · [PDF](https://arxiv.org/pdf/2612.41456v1)，2026-12-24。
- **作者：** Yiran Guan、Cheng Wang（共同一作）、Yuhan Liu、Pei Fu、Zhenbo Luo、Jian Luan、Dingkang Liang、Xiang Bai。
- **机构：** 华中科技大学、小米 SeerRay-Lab。
- **核对范围：** v1 21页正文§1–6、参考文献、附录A–H、表1–14、图1–8；另查固定源码、项目页与4B/9B模型卡。
- **通读：** 已完成

## 核读笔记

- 每帧16×16 patch先经4层StreamLink（复制ViT最后四层），保留第一帧anchor、8帧滑窗、所有过去相机token；零初始化残差映射接入32×32合并视觉token及相机query。Qwen3.5交替全注意和Gated DeltaNet。 DPT从多层隐状态解码深度，四层相机头输出9维位姿/FoV；训练用首帧有效深度尺度归一化，尺度头回归对数米制尺度。推理用当前尺度，不需要独立几何网络；辅助相机头只在训练使用。
- 36数据集、190,805唯一序列（43份列表）、995,000语言样本及约86M几何帧；64张H100 41,459步，几何rank配比95%→30%，训练ViT、几何头、全线性层rank16 LoRA。按采集场景而非文件名排除评测重叠。
- 表1/2：4B Co3Dv2 AUC@30 75.80（CUT3R75.35），KITTI δ1 .944（.883），VSI74.2（原Qwen54.4）；OST65.9，Stream3D 67.5/ATA96.1，MindCube88.8。9B VSI74.0/MindCube92.5，非所有指标都提升。表10 ScanNet刚体对齐、无尺度拟合ATE .077m vs .121m，轨迹尺度误差≤25%为94%。
- 表5只语言1M VSI66.1→联合74.2；100K条件下单独语言微调可破坏已有几何。表6将预测位姿转成文字再微调，运动问题+5、描述+20.6；非主模型每帧都把几何反馈给LLM。
- 图5 H100、batch1、640×480、CUDA graph，32/90/360帧后31/33/40ms、11/11/14GiB；不含图像解码预处理、回答token或graph重捕获。Stream3D真实评测采样1fps，ATA按时间折扣而非运动控制截止时间。ETH3D跨>90°视角43%相对旋转误差>30°，换GT位姿可大幅减小误差。非机器人策略。
- 附录H资产仅供作者学术用途，不能由主代码Apache许可推断所有资产商用许可。

[知识页](../../wiki/entities/paper-uspace.md)
