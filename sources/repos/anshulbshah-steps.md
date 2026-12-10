# anshulbshah/STEPs

> 来源归档（repo）

- **代码：** <https://github.com/anshulbshah/STEPs>
- **核对快照：** [`3eb0af4`](https://github.com/anshulbshah/STEPs/tree/3eb0af4bc0d677fcfa31a1dd9e49ad33c9783135)
- **开放状态：** 已开源预提取多线索视频特征的自监督训练、BMC2 损失、聚类与 KSL/PC 评测代码。
- **核对范围：** `main.py`、`opts.py`、`methods/{selfsup.py,losses.py,clustering.py,evaluation.py}`、`models/transformer.py`。
- **通读：** 已完成

## 核心入口与模块

- 主入口：`main.py` 调用 `opts.parse_args()` 与 `set_random_seed()`：当 `--train` 开启时调用 `methods/selfsup.py:STEPs_training(args)` 构造轻量 Transformer 编码器并在 `methods/losses.py` 上以自举正样本集合执行多模态对比训练；当 `--test` 开启时调用 `methods/evaluation.py:evaluate()` 结合 `methods/clustering.py`（K-Means / FINCH）计算 KSL F1/IoU 与阶段分类指标。

## 对 wiki 的映射

- [`wiki/entities/paper-sa-ego-132-steps-self-supervised-key-step-extraction-and-lo.md`](../../wiki/entities/paper-sa-ego-132-steps-self-supervised-key-step-extraction-and-lo.md)
