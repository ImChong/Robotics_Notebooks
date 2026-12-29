# Reflex 代码和实验复核

- **类型：** repo
- **代码：** [nikitamounier/reflex-code](https://github.com/nikitamounier/reflex-code/tree/39b1f3af5a60f1cca8ac6feee8ec15ea59d07f96)
- **原文：** [README](https://github.com/nikitamounier/reflex-code/blob/39b1f3af5a60f1cca8ac6feee8ec15ea59d07f96/README.md) · [实验 README](https://github.com/nikitamounier/reflex-code/blob/39b1f3af5a60f1cca8ac6feee8ec15ea59d07f96/experiments/README.md)
- **固定提交：** `39b1f3af5a60f1cca8ac6feee8ec15ea59d07f96`
- **许可证：** Apache-2.0（源码根 LICENSE 与 pyproject 一致；权重另核查）
- **通读：** 已完成
- **核查范围：** 完整读取两份 README、实验 manifest、训练/流式配置；追踪 `sample.py`、`rollout.py`、`reflex/policy.py`、模型共享主干、flow、T5/DINO 前端和权重加载、数据 prepare/HiFi 源和 scaling fit；读取已保存实验数据并执行 CPU 汇总。未逐一重跑所有 GPU 干预实验或仿真、训练、真机，无 PyTorch 和实物。

## 运行与证据
`sample.py` 读取 NPZ（instruction 字符串、time T、images T×2×H×W×3、states T×2×15、可选 valid T×2）。左手优先，状态每手 3 xyz（m）、6 旋转数值、1 夹爪角 rad、5 关节角或零。冻结 T5-base / DINOv2-base 特征另载；16×16 image patch 经学习的 2×2 merge 变成 8×8。共享因果主干保留 4 秒可用观测 KV，时间戳区分测量与发布；动作查询不写入历史缓存。20×2×10 输出绝对记录坐标系的目标及各时刻，旋转采用 6 数表示，不是关节力矩。

`rollout.py` 仅定义 WorldModel 协议（调用者提供具体实现），先推进 1 个目标，再固定 3 个已承诺目标重预测后续，完成余下目标，因此每轮推进 200 ms，非真实硬件计时。代码校验承诺目标、观测时钟与输出有限性；并非物理安全保护。发布 checkpoint 同 `experiments/manifest.yaml` 记录第 114,000 步 275,872,778 参数，配置 horizon=20、action_hz=20、5 次 Euler；相机与状态 15 Hz。CPU 实测 `python -m experiments.report` 正常退出输出 PCA 91.21/80.49%、DCT 96.63%、noise ramp 93.90%、Ora reversal 56.21/96.23% 等；`python -m scaling.fit` 重算拟合指数 -0.080631，2.00× 与 321.17× 留出点误差 +0.31%、+1.20%。这是读作者已存结果的独立复算，不是重做原 GPU 训练或模型因果干预。

- **关联：** [Reflex 节点](../../wiki/entities/nikitamounier-reflex.md)
