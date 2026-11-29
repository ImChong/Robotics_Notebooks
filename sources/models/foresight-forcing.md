# Foresight Forcing 官方权重 / Official Checkpoints

- **原址：** https://huggingface.co/anson233/foresight-forcing
- **版本：** [cb16a46d92efdba5fd4bc7b19c9ce1d3a74f24db](https://huggingface.co/anson233/foresight-forcing/tree/cb16a46d92efdba5fd4bc7b19c9ce1d3a74f24db)
- **关联：** [论文归档](../papers/foresight-forcing_arxiv_2611_30963.md) · [代码归档](../repos/foresight-forcing.md)
- **核对范围：** 固定版模型卡、公开文件清单、下载并解析三组配置和统计量，对照权重文件清单；未下载或执行权重。
- **通读：** 已完成

- `libero/`（LIBERO 与 LIBERO-Plus）、`robotwin-full/`、`robotwin-c2r/` 均有 `model.pt`、`config.yaml`、`dataset_stats.json`。模型、配置及归一化统计量应配套使用。
- 实查各配置的 action/state 模型维数与 `global_min` 数组一致：LIBERO 为 7/8，RoboTwin Full 为 14/14，RoboTwin C2R 为 16/16（C2R 原始动作/状态输入均为 14，转换后为 16）。不要按同一评测基准名复用处理器。
- 该版本未列六项真机评测专用权重或演示训练数据。模型卡未给独立标准许可证标识；其说明指向论文、代码和上游依赖许可，不能直接用代码仓的 MIT 标记推断所有权重都可再分发。

- **Wiki：** [Foresight Forcing](../../wiki/entities/paper-foresight-forcing.md)
