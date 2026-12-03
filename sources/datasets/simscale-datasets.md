# SimScale Datasets | SimScale 仿真轨迹与对象数据集

- **原文：** [Hugging Face 固定版本 bd9765d](https://huggingface.co/datasets/simscale-agentic/simscale-datasets/tree/bd9765db21cf2df24a6224b7ef6d23ff278fd7d3) · [官方代码与发布统计](https://github.com/ARISE-Initiative/simscale/blob/5b9bdd7aa4435de6e8d6eacaaad628f9c7420e52/README.md#2-data--downloads)。
- **核对日期：** 2026-12-03；公开、无需申请，数据卡标注 MIT，第三方材质与 HDRI 的许可另查原来源。
- **核对范围：** 实际读取固定版本的目录和一个 HangMugOnTree 人工源的 LeRobot v2.0 元数据，确认该分片描述 100 条生成轨迹、30 Hz、14 维动作和本体状态（各自 14 维），以及顶视和双腕三路 320×240 RGB。这里的「人工源」描述起始示范，扩增的轨迹仍为仿真生成。
- 官方发布表汇总三个任务、两个来源共 56,908 条轨迹、401.07 小时与 1,200 个对象条目；这不是论文图 7 的训练规模，也不是本次逐文件求和。数据包括 USD 对象、原始与按臂标注的 HDF5 示范、Parquet 和视频组成的 LeRobot 分片、材质及 HDRI。未下载或重放整个数据集。
