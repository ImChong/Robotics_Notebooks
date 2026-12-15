# DSGN 官方仓库

> 来源归档（repo）

- **标题：** DSGN: A Dual-Stream Gated Network for Scalable Simultaneous Surveillance and Containment
- **类型：** repo
- **链接：** https://github.com/zuozysama/DSGN
- **arXiv：** <https://arxiv.org/abs/2610.34084>
- **入库日期：** 2026-10-28
- **一句话说明：** 将区域巡查和目标围堵分别编码，再以情境门控协调分散覆盖与聚拢包围的切换。
- **沉淀到 wiki：** [`wiki/entities/paper-dsgn.md`](../../wiki/entities/paper-dsgn.md)

## 固定版本与评测源码

- [aff984da7b49153c9f0906da60808b7126431b63](https://github.com/zuozysama/DSGN/tree/aff984da7b49153c9f0906da60808b7126431b63)，代码 MIT，论文 PDF 不适用代码许可证。
- 阅读 README、`run_experiment.py`、`train_rl_with_configs.py`、`config/` 与 `environment/` 对应测试环境入口。评测使用 `main_experiment_process` 读取规模配置，构建模拟环境和代理；权重缺失时会提示并落到随机权重。
- 仓库发布仿真实现。是否提供对应论文表格的训练权重，要按固定实验配置核对。
