# Ma-Lab-Berkeley/Nestor 官方实现

- **仓库：** https://github.com/Ma-Lab-Berkeley/Nestor
- **版本：** [固定提交 8aa100d](https://github.com/Ma-Lab-Berkeley/Nestor/tree/8aa100d12a53034d42e5951ada35e614753b5ab5)
- **论文：** [arXiv:2610.31818v1](../papers/nested_sparsity_arxiv_2610_31818.md)
- **项目页：** [Nestor](../sites/nestor.md)
- **核对日期：** 2026-12-01
- **核对范围：** README、pyproject、实验注册、训练管线、SequenceModel 和 Nestor block 前向；未覆盖所有 CUDA/Triton 分支或实跑训练。
- **通读：** 已完成
- **开放状态：** 源码可浏览和克隆；固定提交根目录未见独立 LICENSE，pyproject 未标许可证，不能据此断言再分发授权。未找到可下载的作者权重。

## 已核源码入口

- `scripts/preprocess_dclm.py` 处理本地 DCLM 文档为 cl100k token 的平面二进制。README 的样例 11B-token 数据文件不是论文采样顺序等价重建；作者指出需按相同源 shards 从完整 105B-token 语料采样，且保持训练预算和验证预处理参数。
- `nestor/cli.py::main` 找到 `nestor/experiments/pretrain.py` 的注册实验，根据 job 配置调用 `TrainPipeline.from_config(...).run()` 或评估管线。训练管线构建数据装载器与模型，组装 trainer。
- `nestor/models/sequence.py::SequenceModel` 将 batch 编码交给 backbone；`nestor/backbones/nestor.py::Nestor.forward` 逐块调用 `NestorBlock.forward`，其中 group router 选择注意力列（全路由旁路另计），块内层做注意力与专家更新，再经任务头或融合损失路径。
- `scripts/eval_heldout.py` 读取本地产生的 checkpoint 与验证 token 文件；长上下文和领域适配入口在 `scripts/` 与 `nestor/continual/`。README 推荐开启指定快速路径；速度与精度应分别验证，不用估算 FLOPs 代替吞吐实测。

## 对 wiki 的映射

- [Nestor 论文详情](../../wiki/entities/paper-nestor-nested-sparsity.md)
