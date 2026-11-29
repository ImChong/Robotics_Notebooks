# Foresight Forcing 作者源码 / Official Implementation

- **原址：** https://github.com/anson2333/ForesightForcing
- **版本：** [6ad053008f2be53617112802c1dfbb0d2a0cd067](https://github.com/anson2333/ForesightForcing/tree/6ad053008f2be53617112802c1dfbb0d2a0cd067)
- **许可：** 代码仓 MIT；上游模型、数据和权重需各自核对许可。
- **项目：** https://anson2333.github.io/foresight-forcing/
- **关联：** [论文归档](../papers/foresight-forcing_arxiv_2611_30963.md) · [模型归档](../models/foresight-forcing.md)
- **核对范围：** README 的数据、训练、仿真评估说明；RoboTwin launcher、manager、worker、策略适配器和 FLUX.2 相关模型推理接口；未运行外部基准或模型。
- **通读：** 已完成

- `scripts/flux2/run_train_flux2_klein_imagewam.sh` 启动训练；README 指向预处理的 LIBERO/RoboTwin 仿真数据、固定 VGGT 子模块及 FLUX.2 基座版本。
- `scripts/flux2/run_eval_flux2_robotwin.sh` 启动 manager，调度 `eval_robotwin_single.py`；后者把策略适配器接进外部 RoboTwin 的 `script/eval_policy.py`。适配器用匹配的统计量归一化关节状态、还原动作，逐个执行队列中的 qpos 动作。
- 标准 RoboTwin 入口与 `run_eval_flux2_robotwin_ee16.sh` 的 16D 接口不互换；RoboTwin 本身不在仓库。重跑论文表格应核查每任务评测次数等 overrides，不能用 launcher 默认值当论文参数。

- **Wiki：** [Foresight Forcing](../../wiki/entities/paper-foresight-forcing.md)
