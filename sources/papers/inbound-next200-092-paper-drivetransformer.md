# DriveTransformer（DriveTransformer: Unified Transformer for Scalable End-to-End Autonomous Driving · arXiv:2503.07656）｜固定一手资料核对

- **类型：** papers
- **一手原文：** <https://arxiv.org/pdf/2503.07656v2>
- **核对范围：** 统一 Transformer、Bench2Drive 仿真闭环与 Table 1–2、限制。
- **核对日期：** 2026-12-12
- **通读：** 已完成

## 核对要点

表 1 的 DriveTransformer-Large 闭环驾驶分 63.46、成功率 35.01%；VAD 为 42.35/15.00%。211.7 ms 来自 A6000 上 CARLA 推理步，不是传感器到控制总时延。

## 工程应用与适用边界

端到端驾驶对比要固定闭环仿真路线、感知输入和算力，同时保留舒适度及效率列。

闭环结果是 CARLA；开放环平均 L2 使用两秒 2 Hz 预测，不能代替真实道路安全。
