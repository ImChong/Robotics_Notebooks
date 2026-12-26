# Sigmoid Loss for Language Image Pre-Training（SigLIP）

- **类型：** paper
- **作者：** Xiaohua Zhai、Basil Mustafa、Alexander Kolesnikov、Lucas Beyer（Google DeepMind Zürich）
- **论文：** [arXiv:2303.15343v4](https://arxiv.org/abs/2303.15343v4) · [PDF](https://arxiv.org/pdf/2303.15343v4) · [ICCV 2023](https://openaccess.thecvf.com/content/ICCV2023/papers/Zhai_Sigmoid_Loss_for_Language_Image_Pre-Training_ICCV_2023_paper.pdf)
- **发表：** ICCV 2023 Oral；2023-09-27 v4 增补 Base/Large/So400M 结果，以下数值按 v4，不混用会议论文早期表格。
- **核对范围：** 2026-12-26 获取 arXiv v4 PDF 17 页，阅读 §1–5、Algorithm 1、Fig.1–8、Table 1–9、附录 A–F（训练、消融、36 语言检索、噪声与 model card）；核对官方 Big Vision 的 README、LICENSE、图文模型配置、训练器、双塔模型源代码（固定提交 7f662cea36eedf97ec34719202edfe3f1953de5b），未下载完整预训练数据与模型或运行 TPU 训练。
- **通读：** 已完成
- **代码：** [Big Vision](https://github.com/google-research/big_vision)，Apache-2.0；[SigLIP trainer](https://github.com/google-research/big_vision/blob/7f662cea36eedf97ec34719202edfe3f1953de5b/big_vision/trainers/proj/image_text/siglip.py)，[双塔实现与权重映射](https://github.com/google-research/big_vision/blob/7f662cea36eedf97ec34719202edfe3f1953de5b/big_vision/models/proj/image_text/two_towers.py)。
- **入库日期：** 2026-12-26（升级既有清单节点）
- **PDF SHA256：** 2efade8de3baeffe9eba759aab9f510ea8f8ac3c365f02f0da75d9baf9ffa2db

## 原文核对

- §3.1–3.3：双塔各自 L2 归一化，学习 log-temperature 与 bias；Algorithm 1 使用 logits = exp(t') × 余弦相似度 + b，匹配为 +1、交叉配对为 −1。损失为每对负 log-sigmoid 求和再除以图文对数量 B，而非 B²。默认 t'=log(10)，b=-10；正文公式与 Algorithm 1 的偏置写法要据伪码和源码校准。
- 分块实现（§3.3 Fig.1）：每个设备本地 b=B/D；交换文本表示，分别累计本地/远端负样本，最后求和；瞬时局部矩阵从 B² 降到 b²，全部负样本计算量仍是二次级别。当前公开训练器明确 TODO chunked shard_map，实际计算全局 dot 与符号标签、逐行 sum 后 mean，不应把论文分块直接标为当前代码已经提供。
- §4.1–4.6：SigLiT 冻结预训练图像塔（可预计算图像表示），与从零或解冻初始化的 SigLIP 区分。四 TPU-v4 / 两天、g/14 图像塔 + L 文本塔、20k batch 达 ImageNet zero-shot 84.5%；B/16 从零 32 TPU-v4 / 五天 73.4%。Table 3 更长训练后的 SO400M/14、729 patches 为 83.2%，不是四芯片实验。Table 1 首行表格 79.8%，文字/表注 79.7%，保留原文差异。
- Table 5 9B 已见样本下 B/16 模型：4k batch sigmoid/softmax 68.4/66.6；32k 73.4/72.9；307k 71.6/72.6。Table 8 SigLiT 在 18B 样本、1024k batch 84.7%，32k 84.6%。说明优势受 batch、训练预算与模型设定影响，非越大越好。
- §4.3/4.6，Table 2/9：多语言词表 250k 使用 96 维瓶颈投影至 768；30B 样本 32k batch 的 XM3600 36 语言平均 T→I 34.9%；扩展训练后 42.6%（I→T 54.1%）。§4.7–4.10：Adam/AdaFactor beta2=0.95 缓解梯度尖峰；去掉容易负样本不等价于任意删负样本；b=-10 的 8k 消融 INet 63.0 vs 无偏置 62.0；人工损坏测试不等于任意噪声鲁棒。
- 附录 F：双塔等宽 B/L/SO400M 分别 768/1024/1152 维；原文视觉任务为分类检索，不是动作规划、抓取或真机控制。WebLI 非全部公开数据的可复刻训练清单；官方代码和权重映射可用于下游，但不能声明完整预训练数据已开放。

## 对 wiki 的映射

- [SigLIP](../../wiki/entities/paper-rcl-2303-15343-sigmoid-loss-for-language-image-pre-training.md)
- [SmolVLA](../../wiki/entities/paper-smolvla.md) §3.1 中 SmolVLM2 使用 SigLIP 视觉编码器，将图像 token 与语言、本体状态联合输入模型；不是机器人动作生成损失。
