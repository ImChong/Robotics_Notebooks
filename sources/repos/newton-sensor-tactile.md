# Newton 1.9.0：SensorTactile 官方源码

- **类型：** repo / released source
- **上游：** <https://github.com/newton-physics/newton>
- **版本：** v1.9.0（`56dd2bfd51de05685693de631222687bfb5676ea`）；Newton 代码为 Apache-2.0。
- **核对记录：** 静态核对传感器实现与官方回放示例；未执行代码、GPU 仿真或策略训练。

## 可复查入口

- [SensorTactile 实现](https://github.com/newton-physics/newton/blob/56dd2bfd51de05685693de631222687bfb5676ea/newton/_src/sensors/sensor_tactile.py)：从 `CollisionPipeline` 继承压力函数和相关参数；`update(state)` 按当前位姿准备坐标变换，再以 Warp 内核求法向平衡位置，输出米制变形和逐点状态位。
- [Sharpa 回放示例](https://github.com/newton-physics/newton/blob/56dd2bfd51de05685693de631222687bfb5676ea/newton/examples/sensors/example_sensor_tactile.py)：`python -m newton.examples sensor_tactile`；使用 `flexiv_rizon4s_sharpa_wave` 资产，按录制关节位置做正运动学，再更新和绘制触觉图。虽然创建 `CollisionPipeline`，但不调用 `collide()`，也没有求解器步进，不是论文式闭环训练复现。
- [SensorTactile API](https://newton-physics.github.io/newton/stable/api/_generated/newton.sensors.SensorTactile.html)：读数只描述法向变形；`UNRESOLVED` 等状态不能直接当作有效零接触；官方示例仅为了绘图而屏蔽部分下界读数。
