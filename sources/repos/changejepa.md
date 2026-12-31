# ChangeJEPA 官方实现与权重

- **代码：** [1e12Leon/ChangeJEPA](https://github.com/1e12Leon/ChangeJEPA)，固定提交 [dbc1b3bb1a3560c2ba02c4965228db75b84d8cac](https://github.com/1e12Leon/ChangeJEPA/tree/dbc1b3bb1a3560c2ba02c4965228db75b84d8cac)
- **论文：** https://arxiv.org/abs/2612.32781v2
- **项目页：** https://changejepa.github.io/
- **模型：** [1e12Leon/ChangeJEPA](https://huggingface.co/1e12Leon/ChangeJEPA/tree/33466c341074e97bc218d94b3dc692058d087fa7)，固定 HF revision `33466c341074e97bc218d94b3dc692058d087fa7`，12-30 03:55 UTC
- **核对范围：** README、docs/environment.md、入口及 `changejepa/` 主要模块、测试/目录、HF model card 和 THIRD_PARTY_NOTICES、文件元数据；2026-12-31。
- **许可证：** HF 模型 Apache-2.0；上游 LeWM 目录 MIT、数据 model card notice 标记 MIT。GitHub 根未见独立 LICENSE，不能据 HF 许可证推断所有训练源码同许可。

## 运行路径

1. `prepare.py --init` 读取原 HDF5，`splits.py` 留出测试 episode，`protocol.starts` 保证完整25步窗口，写测量和动作缓存。 `pretrain.py` 预训 LeWM、`train.py` 训练 `Motion`，`training.py::loss` 监督多时域和有效坐标。
2. `infer.py predict|plan` 读取224×224 RGB 和 native action 数组，`model.load` 载入 checkpoint；`rgb.measure` 生成观测几何，缺失用 NaN；`Planner.solve` 通过 `Library` 检索与 CEM 调用 `GoalCost.get_cost` 预测、评分，第一次返25动作、后续5动作； `evaluation.py::FeedbackPolicy` 持续更新RGB历史与重规划，`verify.py --plan` 验证哈希、已存档结果及固定输入规划，不等于复现模拟器闭环。
3. HF 文件清单实见83项，4任务各3 `encoders.pt`、每 split a/b 两个 `motion_*.pt`，合计24预测器/12编码器，附统计、`prior.npz`、`evaluation.json`、`checksums.json`、示例输入。官方模型卡四任务完整包合计395.4 MiB。四个 HDF5 源：quentinll/lewm-tworooms、lewm-pusht、lewm-reacher、lewm-cube。未下载二进制；不把清单当 GPU/真机运行结果。
4. 核对固定源码19个核心 Python 文件 AST 通过，并隔离实际 `protocol.starts` 与 `planning.SCHEDULE`，对窗口不越 episode/拒绝错误长度、执行块序列、50动作预算4/4断言通过。当前环境缺 torch、cv2、h5py，未跑官方完整 CPU 单测或模型推理、训练与仿真。

## 对 wiki 的映射

- [ChangeJEPA](../../wiki/entities/paper-changejepa.md)
- [项目页来源](../sites/changejepa.md) / [论文通读](../papers/changejepa_arxiv_2612_32781.md)
