# InstinctMJ SuperMimic：G1 感知跟踪与 AMP 目标跑酷 | InstinctMJ SuperMimic: Perceptive Tracking and AMP Parkour for G1

- **仓库：** [官方分支](https://github.com/project-instinct/InstinctMJ/tree/supermimic) · [固定提交](https://github.com/project-instinct/InstinctMJ/tree/f40bcf0f20123147f7c518ec6da989e511c4ec11)。
- **核对范围：** 官方 README、任务配置、训练与评测入口、历史结果、可下载资产说明和许可。
- **通读：** 已完成
- **许可与归属：** CC BY-NC 4.0，部分复用组件各循上游 MIT。此为基于 supermimic_vibed 的社区实现，不是原论文或 LuBan 的官方代码。

| 固定源码 | 作用 |
|---|---|
| [src/instinct_mj/rl/supermimic/README.md](https://github.com/project-instinct/InstinctMJ/blob/f40bcf0f20123147f7c518ec6da989e511c4ec11/src/instinct_mj/rl/supermimic/README.md) | 跟踪方法、历史评测和发布资产 |
| [src/instinct_mj/scripts/supermimic/train_parkour.py](https://github.com/project-instinct/InstinctMJ/blob/f40bcf0f20123147f7c518ec6da989e511c4ec11/src/instinct_mj/scripts/supermimic/train_parkour.py) | 注册 Instinct-Parkour-Target-Amp-SuperMimic-G1-v0，加载任务并启动 |
| [src/instinct_mj/rl/supermimic/parkour/runner.py](https://github.com/project-instinct/InstinctMJ/blob/f40bcf0f20123147f7c518ec6da989e511c4ec11/src/instinct_mj/rl/supermimic/parkour/runner.py) | style_update、sample_valid_starts、policy_update；命令连续区间和梯度更新 |

作者在 RTX 3090、1,024 个环境、8,000 轮训练的跟踪任务中报告 Render 94.9%、Latent 96.9%。前者是 3 个评测种子各 256 环境，后者来自合并前运行的 128 环境，不能当作严格同口径比较；两者都不是 AMP 跑酷成绩。检查点可用于回放或 ONNX 导出，旧 Latent 世界模型状态不能按合并后实现续训。未核实 AMP 入口的量化成绩或真机数据。本次未运行训练或仿真。

- **对 wiki 的映射：** [详情](../../wiki/entities/instinctmj-supermimic.md)
