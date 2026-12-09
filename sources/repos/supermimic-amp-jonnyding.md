# JonnyDing/supermimic_AMP：G1 世界模型强化学习与部署 | G1 World-Model Reinforcement Learning and Deployment

- **类型：** repo
- **原文：** [supermimic 分支](https://github.com/JonnyDing/supermimic_AMP/tree/supermimic)，固定到 [596dfe3](https://github.com/JonnyDing/supermimic_AMP/tree/596dfe37e0f75769b635386cd589960cce7faaa2)。
- **核对范围：** 该版本根目录中英文 README、SuperMimic 模块说明、安装依赖、任务表、训练主循环、检查点、导出与部署说明、仿真报告及许可文件。
- **通读：** 已完成
- **与 InstinctMJ 的关系：** 对比两边公开分支提交 `596dfe3` 与 `f40bcf0`，未找到共同提交祖先；相同方法名不能用来判断两者是同一 Git 分支或同一个发布物。
- **许可：** 根目录未见独立 LICENSE；`supermimic/licenses/supermimic_vibed.MIT` 为标注 ETH Zurich、Chong Zhang 的上游声明，不据此给整个仓库、动作素材或权重判定 MIT。

| 公开代码位置 | 核对结果 |
|---|---|
| `scripts/train.py`、`supermimic/cli.py` | 解析任务并使用共享 WMRL 入口；`supermimic` 是默认 `wmrl` 后端的别名。 |
| `supermimic/train_fast.py`、`core/collection.py` | mjlab 仿真步写入回放，按连续窗口拟合动力学；仅 AMP 任务更新判别器；冻结世界模型和价值网络参数后沿想象轨迹反传更新 actor，再用 GAE 更新 critic。 |
| `supermimic/core/fast.py`、`supermimic/core/task_model.py` | 前者是 AMP 平地解析任务头；后者给其余任务提供学习式观测、奖励、终止与恢复计数头，保留显式上下文更新。 |
| `scripts/play.py`、`scripts/export_sim2sim.py`、`scripts/sim2sim.py` | 四项任务可按匹配检查点播放；导出及原生 MuJoCo CPU 回放只支持 AMP Flat。 |
| `deploy/deploy_g1_cpp.py`、`deploy/policy_core.py`、`deploy/cpp/transport.cpp` | Python 执行 ONNX 策略，原生 C++ Unitree SDK2 负责 DDS 传输。 |

仓库跟踪 66,000 步检查点及 `deploy/wmrl_66000/` 部署资产；随仓报告仅是从标称姿态开始、无随机化、给定前进指令的 60 秒单次 CPU 仿真，不是跌倒恢复统计。真机动图只说明作者做过展示，文档明确提示恢复后状态不保证。本次核查源码与报告，并通过 12 个入口和核心 Python 文件的 AST 解析；未加载权重、运行训练、仿真或实机。

- **对 wiki 的映射：** [SuperMimic AMP](../../wiki/entities/supermimic-amp-jonnyding.md)
