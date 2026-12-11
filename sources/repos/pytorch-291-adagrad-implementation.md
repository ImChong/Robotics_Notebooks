# PyTorch 2.9.1 Adagrad：官方 API 与实现

- **类型：** 官方技术文档及源代码
- **原文：** [PyTorch 2.9 Adagrad API](https://docs.pytorch.org/docs/2.9/generated/torch.optim.Adagrad.html)；[2.9.1 固定实现](https://github.com/pytorch/pytorch/blob/d38164a545b4a4e4e0cf73ce67173f70574890b6/torch/optim/adagrad.py)（文件 blob `00b3c9c28774f0df6072bc3c2c7696186c2a76f2`）。
- **通读：** 已完成
- **核对范围：** API 的对角递推、参数和实现路径边界；源文件的初始化、步计数、`step`、函数分派，以及单张量稠密与稀疏分支。状态累计量先更新；PyTorch 使用根号外的 `eps`，稀疏路径拒绝非零 `weight_decay`。未执行。
- **历史背景：** [Duchi、Hazan、Singer（JMLR 2011）](https://jmlr.org/papers/v12/duchi11a.html) 的 §1.1、§3、§6 用于核对对角预条件、适用范围与在线实验；本条的「通读」对应上面的官方 API 与实现范围，不代表为历史论文及技术附录另做完整归档。
