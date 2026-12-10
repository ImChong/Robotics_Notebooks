# state-spaces/s4：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/state-spaces/s4
- **入库日期：** 2026-12-10
- **核对范围：** 在提交 `e757cef57d89e448c413de7325ed5601aceaac13` 下通读 `README.md`、`LICENSE`、`Makefile`、`requirements.txt`、`extensions/kernels/setup.py`、`train.py`、`example.py`、`checkpoints/evaluate.py`、`models/sashimi/sc09_classifier/train_speech_commands.py` 与 `src/utils/train.py`。
- **通读：** 已完成
- **核对的提交：** `e757cef57d89e448c413de7325ed5601aceaac13`
- **README：** https://github.com/state-spaces/s4/blob/e757cef57d89e448c413de7325ed5601aceaac13/README.md
- **维护方短描述：** Structured state space sequence models
- **文档段落：** 入门指引、训练说明、引用信息
- **核对结论：** 该仓库汇总了 S4、HiPPO、LSSL、SaShiMi、DSS、HTTYH、S4D 与 S4ND 等结构化状态空间序列模型的官方 PyTorch 实现，既提供仅依赖 `models/s4/` 的独立示例脚本 `example.py`，也包含基于 Hydra 与 PyTorch Lightning（`pytorch-lightning==2.0.4`）的完整训练框架 `train.py`（`SequenceLightningModule`）。针对核心 Cauchy 核计算，仓库在 `extensions/kernels/setup.py` 提供自定义 CUDA 扩展 `structured_kernels`，并在缺少编译扩展或 PyKeOps 时回退到纯 PyTorch 朴素实现。全仓根目录 `LICENSE` 声明为 Apache-2.0 许可。

## 已核对的关键上游文件

- [train.py](https://github.com/state-spaces/s4/blob/e757cef57d89e448c413de7325ed5601aceaac13/train.py)
- [example.py](https://github.com/state-spaces/s4/blob/e757cef57d89e448c413de7325ed5601aceaac13/example.py)
- [extensions/kernels/setup.py](https://github.com/state-spaces/s4/blob/e757cef57d89e448c413de7325ed5601aceaac13/extensions/kernels/setup.py)
- [checkpoints/evaluate.py](https://github.com/state-spaces/s4/blob/e757cef57d89e448c413de7325ed5601aceaac13/checkpoints/evaluate.py)
