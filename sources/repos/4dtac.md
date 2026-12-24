# Haoming99/4DTac

- **代码：** <https://github.com/Haoming99/4DTac>
- **版本：** [c4e11d5cb9d1ad512338d7e2af8dbb0867fd349e](https://github.com/Haoming99/4DTac/tree/c4e11d5cb9d1ad512338d7e2af8dbb0867fd349e)
- **核对日期：** 2026-12-24
- **核对范围：** 402个路径清单，根 README、LICENSE、全部五篇 docs（INSTALL/CHECKPOINTS/UNIVTAC/LIBERO/REAL_ROBOT）；`real/run_robot.py` Observer/主循环、`real/policy_server.py` PolicyRunner、`real/robot/{convention,tactile,executor}.py` 状态与动作接口和拼接、`flexpi/src/flexpi/models/visual_tactile_encoder.py` causal features / mask / renderer 与 `flexpi.py` tactile inputs，`scripts/tactile/train_renderer.py` geom mask，`flexpi/configs/task/twin_4dtac.yaml`、评测脚本调用点。
- **通读：** 已完成
- **许可：** MIT 源码（vendored flex-π 亦 MIT）；发布策略和 renderer 权重 CC BY-NC-SA 4.0，部分初始化继承 N0-TWAM。其他模型数据另行核对。
- **沉淀到 wiki：** [4DTac](../../wiki/entities/paper-4dtac.md)。

## 可执行边界

Stage0/1/2数据和训练脚本可见，UniVTAC、LIBERO/Plus、MuJoCo twin 和真实参考部署均有明确入口。UniVTAC公开数据约111GB；多环境依赖 torch/CUDA、MoGe 与 Isaac Lab，LIBERO 固定 8f1084e、UniVTAC 固定 0dafa10、MoGe 固定 74fbce0。真机还需要第三方模型、实际硬件、标定与用户提供配置；reference runner 非完整监督栈。

- 实际通信：`state8`、双 RGB/depth、`tactile_vis(2,392,7)`、`tactile_cond(26,)`。训练 renderer 将索引0–13、14、16–18保留，其余 mask，论文18维是有效维。
- `PolicyRunner.stream_kw` 输出当前触觉条件（joint_tactile=False），而训练配置 joint_tactile=True + stream dropout；不能把所有真实评测都理解为同一开关组合。
- 异步动作块返回32×7，`StreamingExecutor.splice` 与 servoJ线程分别衔接计划和插值；本次静态核对，并未调用真实机械臂或做模型推理。
- checkpoint 见[模型卡](../models/4dtac.md)，原文见[论文](../papers/4dtac-arxiv-2612-36281.md)。
