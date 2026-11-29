# DemoFoundry 真实与代理视频配对 / Real–Proxy Video Pairs

- **数据：** [固定版 Hugging Face](https://huggingface.co/datasets/RobbinWang123/DemoFoundry/tree/4f341b1c1848d792aa78ae6670f31eb81daf5750)
- **版本：** `4f341b1c1848d792aa78ae6670f31eb81daf5750`；数据卡标 MIT，底层实拍素材来源与使用边界另核。
- **核对范围：** 数据卡全文、官方 API 文件清单；按数据源、episode 与相机目录核对 `real.mp4` 和 `sim.mp4`，未下载所有视频。
- **通读：** 已完成

- 文件树中每个配对目录有一条实拍和一条仿真；实查 **946 对 / 1,892 个 MP4 文件**（RH20T 587、RoboMIND 174、AgiBot World 105、DROID 80 对），预览的 1,892 行为单视频行，不能当作配对数。
- [论文](../papers/demofoundry_arxiv_2611_34671.md) 报告构造 1,884 对、约 25.4 小时，公开快照与实验统计不能对齐，未见逐项映射说明，不假定它们是同一覆盖范围。公开配对包也不同于 Marvin 动作标注演示导出的 NPZ。
