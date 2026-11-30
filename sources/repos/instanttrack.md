# InstantTrack：官方源码与实验记录

- **类型：** repo
- **链接：** <https://github.com/Huy-Quang-Dao/instantTrack>
- **项目页：** [InstantTrack 项目页归档](../sites/instanttrack.md)
- **核对版本：** [主分支 5aab1bc](https://github.com/Huy-Quang-Dao/instantTrack/tree/5aab1bca1b31f2b8ba43cab6707210d665a96092)、[v1.4.1 发布](https://github.com/Huy-Quang-Dao/instantTrack/releases/tag/v1.4.1)
- **核对范围：** 通读官方 README；核对版本说明、预设、训练与评估入口、计时脚本、许可，以及 33 个运行的配置和评估 CSV；未执行训练、仿真或真机测试。
- **通读：** 已完成
- **许可证：** 代码 MIT；LAFAN1 数据及其衍生视频、训练检查点不适用代码 MIT，按作者声明仅供非商业研究与展示。
- **入库日期：** 2026-10-29；2026-11-30 复核
- **沉淀到 wiki：** [InstantTrack](../../wiki/entities/instanttrack.md)

## 一手资料入口

- [README 与评测口径](https://github.com/Huy-Quang-Dao/instantTrack/blob/5aab1bca1b31f2b8ba43cab6707210d665a96092/README.md)、[版本历史](https://github.com/Huy-Quang-Dao/instantTrack/blob/5aab1bca1b31f2b8ba43cab6707210d665a96092/CHANGELOG.md)、[引用元数据](https://github.com/Huy-Quang-Dao/instantTrack/blob/5aab1bca1b31f2b8ba43cab6707210d665a96092/CITATION.cff)。v1.4.1 仅更新引用信息，训练和结果与 v1.4.0 相同。
- [预设](https://github.com/Huy-Quang-Dao/instantTrack/blob/5aab1bca1b31f2b8ba43cab6707210d665a96092/scripts/presets.sh)、[训练主循环](https://github.com/Huy-Quang-Dao/instantTrack/blob/5aab1bca1b31f2b8ba43cab6707210d665a96092/src/instanttrack/train.py)、[批量评估](https://github.com/Huy-Quang-Dao/instantTrack/blob/5aab1bca1b31f2b8ba43cab6707210d665a96092/tools/eval_batch.py)、[计时规则](https://github.com/Huy-Quang-Dao/instantTrack/blob/5aab1bca1b31f2b8ba43cab6707210d665a96092/tools/time_to_target.py)。
- [公开运行记录](https://github.com/Huy-Quang-Dao/instantTrack/tree/5aab1bca1b31f2b8ba43cab6707210d665a96092/results/runs)：按每 100 次迭代取 checkpoint，连续三点归一化回报 ≥0.82 且失败数为零，记录第一点的训练墙钟时间。用配置与四次重复评估汇总重算：v1.3 对照 15 个种子均值 3.09 分钟，v1.4 开发配置 15 个种子均值 2.74 分钟，发布预设 3 个种子均值 2.77 分钟。
- [第三方许可](https://github.com/Huy-Quang-Dao/instantTrack/blob/5aab1bca1b31f2b8ba43cab6707210d665a96092/THIRD_PARTY_NOTICES.md)、[G1 重定向与资产数据入口](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset)。仓库包含 ONNX 导出与播放脚本；上述提交文件树和 v1.4.1 GitHub Release 无预训练权重附件，未核查外部权重分发。
