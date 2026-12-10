# 工业机械臂工作站交付流程 · Industrial Manipulator Workcell Commissioning：一手资料

- **类型：** 官方文档核对
- **核对日期：** 2026-12-10
- **核对范围：** 通读 UR PolyScope 5.20 的 TCP Configuration 和 Move 两节、MoveIt 2 Rolling 的 Time Parameterization 教程、OpenCV 4.13.0 的 calibrateHandEye 条目、ABB RobotStudio Desktop 的虚拟控制器说明；ISO 公开目录仅用于核对标准名称及范围，不声称通读标准正文。
- **通读：** 已完成
- **对应页面：** [机器人操作系统与末端执行器](../../wiki/methods/robotic-manipulation-systems.md)

## 官方资料与口径

- [Universal Robots：TCP Configuration](https://www.universal-robots.com/manuals/EN/HTML/SW5_20/Content/prod-usr-man/software/PolyScope/content/installation_g5/installation_TCP_configuration_en.htm)：TCP 相对输出法兰设置位置与姿态；线性运动应用当前激活的 TCP。
- [Universal Robots：Move](https://www.universal-robots.com/manuals/EN/HTML/SW5_20/Content/prod-usr-man/software/PolyScope/content/BasicProgNodes/commandtab_move_en.htm)：MoveJ 在关节空间计算，不保证工具走直线；MoveL 约束活动 TCP 走直线；MoveP 则用于特定工艺的速度与拐角过渡。
- [ABB：RobotStudio Desktop](https://new.abb.com/products/robotics/nl/software-and-digital/robotstudio/robotstudio-desktop)：以虚拟控制器离线运行机器人程序与配置；不等于测得真实工位的工具、夹具、负载或安装偏差。
- [MoveIt 2：Time Parameterization](https://moveit.picknik.ai/main/doc/examples/time_parameterization/time_parameterization_tutorial.html)：运动学路径之后才赋予时间、速度和加速度；TOTG 的重采样可在容差内偏离原路径，应按需再做碰撞检查；如需加加速度限制，可接 Ruckig 平滑。
- [OpenCV：calibrateHandEye](https://docs.opencv.org/4.13.0/d9/d0c/group__calib3d.html)：腕装示例的输入是夹具相对基座和靶标相对相机的配对姿态，输出是相机到夹具的刚体变换。至少需要两个非平行旋转轴的相对运动；最低可解条件不是稳健采样建议。
- [ISO 9283:1998 官方目录](https://www.iso.org/standard/22244.html)：工业操作机器人性能指标与对应测试方法的入口；此处未核查付费条文，不据目录给出强制次数、公差或工位认证结论。

## 未核对的运行边界

本次核对公开文档，不涉及厂商控制器内部源码、软件许可下的实机程序、工作站联调或绝对/重复定位测量。
