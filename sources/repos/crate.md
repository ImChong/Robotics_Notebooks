# Ma-Lab-Berkeley/CRATE 官方代码

- **类型：** repo
- **链接：** <https://github.com/Ma-Lab-Berkeley/CRATE>
- **版本：** [674408fa82475fe1f172aa8213e21d4ba608afc4](https://github.com/Ma-Lab-Berkeley/CRATE/tree/674408fa82475fe1f172aa8213e21d4ba608afc4)
- **论文：** <https://arxiv.org/abs/2306.01129>
- **核对日期：** 2026-12-24
- **核对范围：** 固定提交文件树、README、model/crate.py、main.py、finetune.py 训练调用链及 vis_utils/coding_rate.py、crate_hook.py；后续 MAE/segmentation 模块与本会议版分开。未下载模型文件或复跑 GPU 实验。
- **通读：** 已完成

## 运行入口与发布边界

- [model/crate.py](https://github.com/Ma-Lab-Berkeley/CRATE/blob/674408fa82475fe1f172aa8213e21d4ba608afc4/model/crate.py)：224×224 RGB / patch16 → 196 个 patch 加 CLS 为 197 token（batch 行优先 B×197×d），LayerNorm、线性嵌入、位置嵌入，后续多个 Transformer block。Tiny d384/6 heads/12 层，Small 576/12/12，Base 768/12/12，Large 1024/16/24；单头宽 d/K。
- Attention 只有一个 qkv Linear（bias=False），共享投影 w，w wᵀ / sqrt(head_dim) → row-softmax → attn·w → concat →独立 Linear to_out；Transformer 做 attn(x)+x 再 ff(grad_x)，ff 外无另一个残差。FeedForward 用 d×d learnable weight，两次 F.linear 产生字典重构梯度，step_size 默认 0.1、lambda 固定 0.1，ReLU。PreNorm 内有 trainable LayerNorm。最终 CLS/mean pooling → LayerNorm + Linear，输出 B×1000 logits（默认 ImageNet）。
- [main.py](https://github.com/Ma-Lab-Berkeley/CRATE/blob/674408fa82475fe1f172aa8213e21d4ba608afc4/main.py)：ImageFolder train/val、模型、LabelSmoothingCrossEntropy、Lion 等 optimizer、autocast/GradScaler、反传、val top1/top5、checkpoint；README 示例 batch512、epoch200、wd0.05，不是会议表 1 的实验配方。
- [finetune.py](https://github.com/Ma-Lab-Berkeley/CRATE/blob/674408fa82475fe1f172aa8213e21d4ba608afc4/finetune.py)：输入 resize224、可选 ImageNet checkpoint 并去旧分类头，CE + AdamW、cosine schedule；末尾 net.cuda()，不能仅凭 device fallback 声称 CPU 完整训练成功。
- [vis_utils/coding_rate.py](https://github.com/Ma-Lab-Berkeley/CRATE/blob/674408fa82475fe1f172aa8213e21d4ba608afc4/vis_utils/coding_rate.py) 用 B×H×N×p 投影按末维归一化，再逐头 logdet，头求和、batch 均值/标准差；[crate_hook.py](https://github.com/Ma-Lab-Berkeley/CRATE/blob/674408fa82475fe1f172aa8213e21d4ba608afc4/vis_utils/crate_hook.py) 在 qkv 线性输出挂 coding-rate hook，在各层第二子模块挂 sparsity hook。应注意这里的测点不等于直接对完整理论目标每项做精确优化。
- MIT 文件在固定树中可见。README 提供 CRATE-S Google Drive 权重链接，T/B/L 标 TODO；另有 CRATE-MAE-B 链接，对应后续 MAE，不属于本会议工作。权重未实下载和校验，不宣称全部模型可复现。公开代码提供分类训练/微调、逐层可视化和后续的 autoencoding 文件；后者不冒充 NeurIPS 2023 原成果。无机器人控制部署代码。

对照 [原文归档](../papers/crate-2023.md)。
