# rail-berkeley/soar

- **URL：** <https://github.com/rail-berkeley/soar>
- **项目页：** <https://auto-improvement.github.io>
- **通读：** 已完成
- **核对范围：** 通读 `rail-berkeley/soar@eabd5f16` 的 `README.md`、`data_collection/orchestrator/robot/main.py` 与 `model_training/experiments/train.py`（WidowX 自主采数编排循环、CogVLM 任务提议/成功预测、SuSIE 子目标生成、GCBC 执行与 JAX/Flax 共训练入口）。

## 运行入口核对

- **提交及入口：** [`rail-berkeley/soar@eabd5f16`](https://github.com/rail-berkeley/soar/tree/eabd5f16a856e484884a22e257a941bb358cea08) · [`data_collection/orchestrator/robot/main.py`](https://github.com/rail-berkeley/soar/blob/eabd5f16a856e484884a22e257a941bb358cea08/data_collection/orchestrator/robot/main.py)、[`model_training/experiments/train.py`](https://github.com/rail-berkeley/soar/blob/eabd5f16a856e484884a22e257a941bb358cea08/model_training/experiments/train.py)
- **核对结果：** 采数端由 `orchestrator/robot/main.py` 连接 `WidowXClient`，循环调用 `task_proposers`、`SubgoalPredictor`（SuSIE）、`gc_policies`（`rollout_subgoal`）与 `SuccessPredictor`（CogVLM）；训练端由 `model_training/experiments/train.py` 基于 JAX/Flax 在 `WidowXDataset`（BridgeData v2 + SOAR-Data）上训练 GCBC。
- **对应条目：** [SOAR](../../wiki/entities/paper-agentic-2407-20635.md)
