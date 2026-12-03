# MOZI RL: Reinforcement and Imitation Learning for the MOZI Desktop Humanoid Robot

- **类型：** 官方代码仓库
- **维护方：** ZhibanpandaRobot / MOZI Contributors（见 `CITATION.cff`）
- **链接：** <https://github.com/ZhibanpandaRobot/mozi_rl>
- **核验版本：** [`493ccd1e3130c7da29f6e10c5738bde8483fb77b`](https://github.com/ZhibanpandaRobot/mozi_rl/tree/493ccd1e3130c7da29f6e10c5738bde8483fb77b)
- **通读：** 已完成
- **通读日期：** 2026-12-03
- **覆盖范围：** 官方 README 全文、模型与策略契约、许可声明；交叉核对任务文档、预检、回放入口和固定提交的文件树。
- **沉淀到 wiki：** [MOZI 墨子桌面双足机器人](../../wiki/entities/mozi-desktop-biped.md)

## 上游定位与核查结果

| 入口 | 核对结果 |
|---|---|
| [README 与任务矩阵](https://github.com/ZhibanpandaRobot/mozi_rl/blob/493ccd1e3130c7da29f6e10c5738bde8483fb77b/README.md) | 分开训练、重定向、离线回放和真机应用；README 收录侧走、起身、舞蹈、立定跳远演示 |
| [模型合同](https://github.com/ZhibanpandaRobot/mozi_rl/blob/493ccd1e3130c7da29f6e10c5738bde8483fb77b/model/README.md) | V1.0 的 19 驱动关节、零位、时间步、模型/策略/舵机顺序和导出清单 |
| [Walk 与 Stand-up 接口](https://github.com/ZhibanpandaRobot/mozi_rl/blob/493ccd1e3130c7da29f6e10c5738bde8483fb77b/rl/tasks/walk/robot.py) | 代码中的 `moziv2` 策略用 63 维观测、18 维动作，不驱动头关节；不是 19 维 SuperMimic 合同 |
| [CPU 回放](https://github.com/ZhibanpandaRobot/mozi_rl/blob/493ccd1e3130c7da29f6e10c5738bde8483fb77b/tools/sim2sim.py) | 读取描述符或 ONNX，以任务配方选择适配器；SuperMimic 的回放与压测不同于真机验证 |
| [许可与材料来源](https://github.com/ZhibanpandaRobot/mozi_rl/blob/493ccd1e3130c7da29f6e10c5738bde8483fb77b/THIRD_PARTY_NOTICES.md) | 项目原创代码和文档为 MIT，第三方适配、示范动作、媒体与资产各看原授权 |

## 发布边界

公开树包含 MJCF、URDF、STL、STS3215 BAM 参数、训练/回放源码、部分动作参考和演示动图。固定提交未跟踪 `rl/runs/`、ONNX 或 PT 文件；因此起身文档所述的随仓教师、初始策略与姿态池未能在公开树验证，也未发现可直接重放的官方策略权重。配套 [mozi_runtime](https://github.com/ZhibanpandaRobot/mozi_runtime) 公共页面显示空仓库；固件、网页工作台和上机发布脚本不在已核验的 `mozi_rl` 中。仿真模型和网格也不是机加工源图、BOM 与整机装配包。
