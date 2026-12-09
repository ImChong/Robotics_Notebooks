# TrackerLab SuperMimic：多机器人运动跟踪的训练与导出 | TrackerLab SuperMimic: Multi-Robot Motion-Tracking Training and Export

- **仓库：** [Renforce-Dynamics/trackerlab-supermimic](https://github.com/Renforce-Dynamics/trackerlab-supermimic)
- **核对版本：** [5d1af04](https://github.com/Renforce-Dynamics/trackerlab-supermimic/tree/5d1af044f1943b7f6347f14ea1d1f9dd1a58a458)，2026-12-09 核对。
- **核对范围：** README、NOTICE、数据流说明、任务注册与准备脚本、PhysX 训练及评估导出入口、可选 Warp 路径和命令控制 AMP 审计；未执行 GPU 仿真或真机部署。
- **通读：** 已完成
- **许可：** 仓库代码 MIT，保留 SuperMimic Vibed 的上游归属和许可；作者注明原始动作数据 CC BY-NC-ND 4.0，机器人资产和 Isaac 组件另循各自条款。
- **开放范围：** 提供数据准备、训练、评测、渲染与导出源码；不随仓提供机器人模型、动作数据或训练权重。

| 入口 | 核对内容 |
|---|---|
| `scripts/rls/supermimic/prepare_resources.py`、`prepare_data.py`、`resources.lock.json` | 固定机器人资源和已经完成重定向的 G1 LAFAN1 数据版本；验证哈希、数值格式及清单，不再做人到机器人重定向。 |
| `source/trackerLab/trackerLab/motion_buffer/motion_lib/supermimic.py`、`managers/supermimic.py` | 把 CSV 重采样为 50 Hz，计算速度和正运动学；另行管理各环境的参考帧及重置。 |
| `scripts/rls/supermimic/train.py`、`source/trackerLab/trackerLab/algorithms/supermimic/runner.py` | 启动 Isaac Sim；保留重置前末状态；采样、拟合 8 步世界模型、用 32 步想象轨迹更新策略。 |
| `scripts/rls/supermimic/evaluate.py`、`render_demo.py`、`export_policy.py` | 确定性完整片段评估；渲染采集的状态回放；导出带归一化的 TorchScript 与关节/尺度元数据。 |
| `scripts/rls/supermimic/train_warp.py`、`docs/command_amp_audit_20261105.md` | 独立 G1 Warp 训练入口；另一条命令控制训练链路使用 AMP，参考 Project Instinct 的第三方实现，不能套用跟踪实验结果。 |

- **验证：** `python -m compileall -q source scripts tests` 通过；`python scripts/rls/supermimic/tasks.py list` 列出 46 个任务标识。未运行依赖 Torch 或仿真器的测试。
- **对 wiki 的映射：** [TrackerLab SuperMimic](../../wiki/entities/trackerlab-supermimic.md)
