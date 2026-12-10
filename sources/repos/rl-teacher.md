# nottombrown/rl-teacher

> 来源归档（repo）

- **代码：** <https://github.com/nottombrown/rl-teacher>（原 OpenAI 博文提及的 `rl-teacher` 由论文合著者 Tom B. Brown 维护）
- **核对快照：** [`b2c2201`](https://github.com/nottombrown/rl-teacher/tree/b2c2201ef39c1143d485063a159f827b20424808)
- **论文：** <https://arxiv.org/abs/1706.03741>（NeurIPS 2017）
- **开放状态：** 已开源基于偏好比较的奖励预测器训练、`parallel-trpo` / `pposgd-mpi` 智能体适配与 Django 人类标注界面 `human-feedback-api/`。
- **核对范围：** `README.md`、`rl_teacher/teach.py`、`rl_teacher/comparison_collectors.py`、`human-feedback-api/`。
- **通读：** 已完成

## 核心入口与模块

- 主入口：`rl_teacher/teach.py:main()` 按 `--predictor`（`rl` / `synth` / `human`）创建 `SyntheticComparisonCollector` 或 `HumanComparisonCollector`（对接 `human-feedback-api` Webapp），先经 `segments_from_rand_rollout()` 采样随机片段完成预训练标注与 `ComparisonRewardPredictor.train_predictor()` 热身，随后包裹 `SegmentVideoRecorder` 并启动 `train_parallel_trpo()` 或 `train_pposgd_mpi()` 在盲化真实奖励的环境中异步训练策略与偏好奖励网络。

## 对 wiki 的映射

- [`wiki/entities/paper-rcl-ref-2062ffd7f6397312bd01-deep-reinforcement-learning-from-human-preferenc.md`](../../wiki/entities/paper-rcl-ref-2062ffd7f6397312bd01-deep-reinforcement-learning-from-human-preferenc.md)
