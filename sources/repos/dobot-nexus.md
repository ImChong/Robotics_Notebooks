# Dobot Nexus：越疆具身策略训练与部署框架 / Modular Embodied AI Platform

- **类型：** repo
- **官方仓库：** <https://github.com/dobotwam/dobot-nexus>
- **固定版本：** [a45fa2c（v1.0.0 合并，2026-11-24）](https://github.com/dobotwam/dobot-nexus/tree/a45fa2cb9aa5b8e0ab97d3383b06147549f09d47)
- **正式发布：** [v1.0.0](https://github.com/dobotwam/dobot-nexus/releases/tag/v1.0.0)，北京时间 2026-11-24 18:26；标签指向 `29385e9`，与此前核对的 `a45fa2c` 文件树相同。
- **机构：** 越疆科技（Dobot）
- **许可：** Apache-2.0；上游权重、数据及机器人 SDK 各自适用其许可。
- **核对范围：** 官方 README、数据/训练/推理/部署起步文档、RECAP、Memory、WM 设计，及源码训练入口、Artifact、推理、14D 双臂桥接与 CPU 契约测试。核对日期 2026-11-29。
- **通读：** 已完成

## 运行入口

| 环节 | 源码路径及职责 |
|---|---|
| 数据 | `data_processing/convert.py` 与 `convert_recap.py` 将受信任的 Dobot 录制数据转成 LeRobot v2.1 |
| 训练 | `src/dobot_nexus/cli/train.py` 调用 `load_config`、`BCTrainer.run`；`core/artifacts.py` 保存 Schema v2 产物 |
| 通用推理 | `src/dobot_nexus/cli/serve.py` 调用 `load_policy`；`inference/policy.py` 恢复元数据和资产，验证状态、相机与输出动作块 |
| 双臂策略 | `examples/real_robot/start_policy_server.sh` 启动策略服务；π0.5 的 Memory 版本用专用 WebSocket 会话历史 |
| 双臂桥接 | `examples/real_robot/dobot_dual_arm_14d/_runtime/dobot_dual_arm_14d.py` 的 `run_openpi_client` 读服务元数据、查握手规格、转换观测、调用 `policy.infer` 并截取动作前缀；机器人服务选择是否执行动作 |
| 设计文件 | `docs/wm/` 仅含方案和伪代码；Wan2.2 WM 与后续 WAM 没有同等可运行实现 |

本次运行官方 `tests.test_config`、`tests.entrypoints.test_robot_wire`，18 个 CPU 测试全部通过，覆盖配置解析与本地协议契约。未跑需 PyTorch 的推理或 WebSocket 联调测试，未连接机器人。

- **Wiki：** [Dobot Nexus](../../wiki/entities/dobot-nexus.md)
