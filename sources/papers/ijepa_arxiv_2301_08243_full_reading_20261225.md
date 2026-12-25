# Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture

- **类型：** 原始论文 / 立场论文
- **论文：** <https://arxiv.org/abs/2301.08243>
- **核对日期：** 2026-12-25
- **版本：** arXiv:2301.08243v3（2023-04-13；CVPR 2023）
- **通读：** 已完成
- **核对范围：** 17 页 PDF，§1–10、图1–6、表1–15、附录A–E（训练与评测、相关工作、掩码消融、全量监督微调、RCDM可视化）；官方仓 README、训练入口和实际损失交叉核查。
- **代码：** <https://github.com/facebookresearch/ijepa>（CC BY-NC 4.0）
- **作者：** Mahmoud Assran、Quentin Duval、Ishan Misra、Piotr Bojanowski、Pascal Vincent、Michael Rabbat、Yann LeCun、Nicolas Ballas
## 原文要点与证据边界

- §3：目标 encoder 在完整图像上先编码再按目标 mask 取出表示，context encoder 只看剔除目标块后的可见 token；每个目标块以位置 token 为条件预测。默认4个目标块各0.15–0.20面积，宽高比0.75–1.5；context 初始0.85–1.0，剔除交叠后才是实际可见比例。
- Appendix A：ViT 不含 CLS，以 target encoder patch 平均池化做全局特征；predictor width 384、B深6、L/H深12、G深16，AdamW/2048 batch、EMA 0.996→1。
- Table 1：IN1K 线性探针 H/14 224分辨率300 epochs 79.3%，H/16 448为81.1%；Table 2 的1%标签 H/16 448为77.3%，属于适配后的半监督指标。Table 5 H/14 IN1K→IN22K 在 Clevr/Dist 72.4→75.0。论文 Figure 1/5 报道 H/14 训练16 A100不足72h，不是单卡72h。
- §9、Appendix C：大目标块、足够可见 context 和多目标预测均影响低样本特征品质；像素监督消融弱于 latent 监督。Appendix E 的条件扩散解码器是冻结模型后训练的可视化工具，不是 I-JEPA 主目标。
- 论文 §3 数式写平方 L2；官方 `src/train.py::loss_fn` 实际 `F.smooth_l1_loss`，并在目标端 LayerNorm、no_grad 后取块，因此复现需注明代码与文中损失形式差异。
- 纯静态图像遮挡表示预测、不是视频动作动力学或可直接驱动机器人的策略。

## 对 wiki 的映射

- [独立详情](../../wiki/entities/paper-sa-2301-08243-i-jepa-self-supervised-learning-from-images-with.md)
