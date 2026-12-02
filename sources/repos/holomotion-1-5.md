# HoloMotion-1.5 官方实现

- **类型：** GitHub repository
- **代码：** <https://github.com/HorizonRobotics/HoloMotion>
- **固定版本：** [ecbbf2d](https://github.com/HorizonRobotics/HoloMotion/tree/ecbbf2d3cc1ceac9776416778658489907a73565)
- **许可：** 官方仓库 Apache-2.0；外部数据依各自许可。
- **核查范围：** [训练指南](https://github.com/HorizonRobotics/HoloMotion/blob/ecbbf2d3cc1ceac9776416778658489907a73565/docs/holomotion_1_5_training.md)、训练入口、专家装配与评测指南。
- **论文：** [arXiv v2 归档](../papers/holomotion_1_5_arxiv_2611_39976.md) · [官方资源](../sites/holomotion-1-5.md)

## 可执行入口

- [train_holomotion_1_5.py](https://github.com/HorizonRobotics/HoloMotion/blob/ecbbf2d3cc1ceac9776416778658489907a73565/holomotion/scripts/training/train_holomotion_1_5.py)：`resolve` 校验阶段配置和 manifest，建立 SuperMimicConfig，再由 `main` 交给 runner。四个子命令 generalist、specialist、router、gate 分属三个训练阶段；`--print-config` 是指南的 CPU 入口核验模式。
- [assemble_holomotion_1_5_bank.py](https://github.com/HorizonRobotics/HoloMotion/blob/ecbbf2d3cc1ceac9776416778658489907a73565/holomotion/scripts/training/assemble_holomotion_1_5_bank.py)：逐组读取专家导出并组装；校验局部专家保留原输出。
- [评测指南](https://github.com/HorizonRobotics/HoloMotion/blob/ecbbf2d3cc1ceac9776416778658489907a73565/holomotion/scripts/evaluation/official_benchmarks.md)：使用 `eval_reference_policy`，分开 HumanTracker、MotionChallenge LAFAN1 与 BONES-SEED。
- 只做了静态核对；未运行训练、导出、三轨评测或硬件。
