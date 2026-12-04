# 小小白 | Xiaoxiaobai 官方仓库

- **维护方：** AI研究室-帆哥与启元机器人团队。
- **原文：** [官方源码与完整 README，固定提交 f4de92b](https://github.com/AI-FanGe/A-MicroRobot-that-can-Rollerskate/tree/f4de92baffe394cd82d5d7140f3a48c4ed7282d4) · [BOM](https://github.com/AI-FanGe/A-MicroRobot-that-can-Rollerskate/blob/f4de92baffe394cd82d5d7140f3a48c4ed7282d4/BOM.md) · [分组件许可证](https://github.com/AI-FanGe/A-MicroRobot-that-can-Rollerskate/blob/f4de92baffe394cd82d5d7140f3a48c4ed7282d4/LICENSE)。
- **核对范围：** 2026-12-04，全文 README、BOM、硬件目录、MjLab 任务、ONNX 导出器、部署调度器、步态输入及设备端执行边界。未复刻硬件或核验实物公差。
- **通读：** 已完成

代码含本地控制与训练、头部固件、安卓客户端和 8 个部署用 ONNX；不把安卓资产目录内的视觉 ONNX 计入运动策略。硬件目录公开 3MF 打印工程与 Rhino 3DM 外形模型。根许可证区分软件 GPL v3、硬件 CC BY-NC-SA 4.0 与字体 SIL OFL，另外保留上游声明。不要把软件许可扩展到硬件或把 CC BY-NC-SA 写成可商用。

## 检阅入口

- `xiaoxiaobai/src/scheduler.py`：50 Hz 默认调度、读取观测与派发动作。
- `xiaoxiaobai/src/observer.py` 与 `moves/walk.py`：本体状态、关节顺序、推理形状与相位。
- `mjlab_xiaoxiaobai/src/mjlab_xiaoxiaobai/scripts/export_onnx.py`：训练检查点导出部署文件。

**CPU headless 验证：** 固定提交按官方 `debug.headless_deploy_check` 路径用 MuJoCo 3.8.1 和 `walk_low_battery_1.onnx`，默认参考姿态起步、2 秒站立窗口、3 秒行走窗口，设置 0.25 m/s，脚本报告未跌倒，但三秒平均平移速度仅 0.022 m/s。观测重力投影最大误差约 2.11e-15，陀螺仪映射误差 0。仅验证仿真部署链与观测映射，不当作速度跟踪、轮滑、真机或设备端时延验证。
