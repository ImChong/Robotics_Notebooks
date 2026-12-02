# sequential-dexterity/SeqDex

- **原始仓库：** [SeqDex](https://github.com/sequential-dexterity/SeqDex)。
- **核对版本：** [`df0af952a7f36276deb5c91436d31959a96fac69`](https://github.com/sequential-dexterity/SeqDex/tree/df0af952a7f36276deb5c91436d31959a96fac69)。
- **通读：** 已完成
- **核对范围：** 完整 README；核对 `train_rlgames.py`、`utils/parse_task.py`、`scripts/bi_optimization.py`、`scripts/evaluation.py`、`policy_sequencing/transition_value_trainer.py`、根 LICENSE 与文件清单。仅静态核对，未下载权重或运行 Isaac Gym。
- **许可：** 根 LICENSE 为 Apache-2.0，README 自称 MIT，且个别代码含上游权利声明。不要把所有文件或外链检查点概括为 MIT；再分发前应向维护者确认并核对各文件。
- **沉淀到 wiki：** [Sequential Dexterity](../../wiki/entities/paper-sequential-dexterity.md)。

仿真入口在 `dexteroushandenvs/`。公开的双向优化入口实际是 `scripts/bi_optimization.py --tasks BlockAssembly`，与 README 的文件名、参数不同。`scripts/evaluation.py` 按固定顺序载入子策略检查点运行，不能与论文真机动态切换协议等同。可行性训练器的此入口读入 HDF5 成功/失败样本，用 4 维输入和 BCE 损失；不能据此声称已复现论文式 (1) 的时序回报回归。GUI 用未蒸馏的全状态策略；权重从 README 外链分发，未验证下载和许可。仓库未见论文 Appendix B 的完整真机部署入口和传感链配置。
