# amazon-far/holosoma：Holosoma-Tracker 发布分支

- **类型：** 训练、重定向、推理与仿真评估实现
- **代码：** https://github.com/amazon-far/holosoma/tree/release/holosoma-tracker
- **固定核查提交：** [c4083a5](https://github.com/amazon-far/holosoma/tree/c4083a5570043a9bcef728a276fd0df322bd7480)
- **项目页：** [项目页归档](../sites/holosoma-tracker.md)
- **报告：** [论文归档](../papers/holosoma-tracker.md)
- **许可：** 仓库 Apache-2.0；固定提交的模型卡将权重许可列为待公布；各训练语料维持上游条款。
- **核对日期：** 2026-12-01

| 入口 | 静态核对结果 |
|---|---|
| `src/holosoma_tracker/README.md` | 按 Local、Global、Global Super Odometry 等 preset 启动 `holosoma.train_agent`；第二阶段用 pose-validity 扩展工具暖启动。 |
| `src/holosoma_tracker/MODEL_CARD.md` | Release v1.0 列 Local、实验 FastSAC、Global MoCap 与 Global Super Odometry 四个 ONNX；GitHub Release API 提供的四个资产 SHA-256 与模型卡一致，未下载运行。 |
| `src/holosoma_inference/holosoma_inference/run_policy.py` | 解析 preset、选择策略类并运行 `NativeTrackerRunner`；`policies/tracker.py` 向原生引擎提交参考窗口与可用根状态。 |
| `src/holosoma_inference/holosoma_cpp/src/tracker_policy.cpp` | 按 ONNX 元数据校对关节顺序、增益和合约，`rl_inference` 向跟踪核心提供状态、根世界位姿及动作参考。 |
| `src/holosoma_tracker/holosoma_tracker/eval/README.md` | 记录 MotionDecode / HumanTracker 的固定版本、数据哈希、指标和容差；不是报告全部模型、真机遥操作和漂移试验的完整重跑包。 |

[知识节点](../../wiki/entities/paper-holosoma-tracker.md)
