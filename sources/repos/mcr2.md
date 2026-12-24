# MCR² 官方实现（2020）

- **类型：** repo
- **链接：** <https://github.com/ryanchankh/mcr2>
- **版本：** [005c2f726eead8ce7476852a4f5b27634a296c28](https://github.com/ryanchankh/mcr2/tree/005c2f726eead8ce7476852a4f5b27634a296c28)
- **论文：** <https://arxiv.org/abs/2006.08558>
- **核对日期：** 2026-12-24
- **核对范围：** 固定提交树、README、loss.py、train_sup.py、train_selfsup.py、train_func.py、augmentloader.py、evaluate.py、cluster.py 中训练、损失、样本分组、分类及聚类实现；未复跑 GPU 训练或下载数据。Ma-Lab-Berkeley/MCR2 README 与 ReduNet (2021) 实现相连，不能用它替换论文指定 2020 仓库。
- **通读：** 已完成

## 实际入口

- [train_sup.py](https://github.com/ryanchankh/mcr2/blob/005c2f726eead8ce7476852a4f5b27634a296c28/train_sup.py)：架构/数据加载（DataParallel CUDA）→ 可选标签腐败 → 前向特征 → MCR² loss → SGD 与分段学习率 → checkpoint。README 主结果的显式配置 500 epoch、128 维、batch 1000、eps 0.5、gam1/gam2=1、lr 0.01；脚本默认 epoch=800、lr=0.001，不能当成复现命令。
- [train_selfsup.py](https://github.com/ryanchankh/mcr2/blob/005c2f726eead8ce7476852a4f5b27634a296c28/train_selfsup.py) 和 [augmentloader.py](https://github.com/ryanchankh/mcr2/blob/005c2f726eead8ce7476852a4f5b27634a296c28/augmentloader.py)：批中每张图像 50 视图（含原始无增强图），输入 batch_idx 而非数据集标签分组，默认顺序抽样可切换。README 控制版命令 --gam1 20 --gam2 0.05，实际实现与论文重新缩放 R 的解释一致（分别调 logdet 中尺度和损失系数）。
- [loss.py](https://github.com/ryanchankh/mcr2/blob/005c2f726eead8ce7476852a4f5b27634a296c28/loss.py)：X 为 m×d，转置 W；从 Y 创建 k×m×m 的稠密对角分组矩阵 Pi，眼阵与 Pi 硬编码 CUDA；eps 参数是 ε²，trace 加 1e−8，经验损失 −gam2·R(gam1) + Rc。另计算未加权理论两项用于记录。大 batch 的稠密分组存储与 logdet 算量需实际测量。
- [evaluate.py](https://github.com/ryanchankh/mcr2/blob/005c2f726eead8ce7476852a4f5b27634a296c28/evaluate.py)：载入保存模型抽取 train/test features，PCA/SVD 最近子空间，kNN、SVM；KMeans/EnSC 聚类在抽取的 train features 上另跑，最佳标签排列 ACC，非控制成功率。train_func.py STL10 loader 在无监督场景合并 train/test（另有 stl10sup 区分），不得当作普通独立测试集分类。
- 未见该原仓独立 LICENSE 文件或正式权重发布入口；公开可读并不等于可商用许可。与后续 [ReduNet 仓库](https://github.com/Ma-Lab-Berkeley/ReduNet) 区分。

对照 [原文](../papers/mcr2-2020.md)。
