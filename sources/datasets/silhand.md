# Leiyao-Cui/SilHand 数据集

- **原文：** [Hugging Face 数据卡](https://huggingface.co/datasets/Leiyao-Cui/SilHand)
- **论文：** https://arxiv.org/abs/2611.16339
- **代码：** https://github.com/leiyaocui/SilHand
- **核对日期：** 2026-12-22。
- **核对范围：** 数据卡全文，包括样本数量、文件结构、训练/验证/测试索引、相机、物体几何、数组字段和引用说明；未下载全部 11.87 GB 数据。
- **通读：** 已完成
- **对应节点：** [SilHand](../../wiki/entities/paper-silhand.md)

数据卡列出 106,775 合成训练样本（60,000 自由手 + 46,775 抓握）和 115,283 个真实测试样本；全部包 629,304 手样本、相机库 210,100 套。真实 train/val 也打包但未用于本文模型训练。数据几何和坐标单位 m；右手；相机矩阵 row-major，按 packed row ID 读，而 test_view_mask 按 split 位置读取。各上游数据集的使用与引用条款需分别遵循。
