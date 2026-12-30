# RT-AGV

- **类型：** repo / mobile robot
- **维护：** userjia123
- **原文：** [README](https://github.com/userjia123/RT-AGV/blob/6006d3d64fa20cea32885e0384acaa70bd8ffa99/README.md) · [中文指南](https://github.com/userjia123/RT-AGV/blob/6006d3d64fa20cea32885e0384acaa70bd8ffa99/docs/guide-zh.md)
- **代码：** https://github.com/userjia123/RT-AGV ，固定 6006d3d64fa20cea32885e0384acaa70bd8ffa99
- **许可：** 根 GPL v3，AGV Web 上游 MIT，RT-Thread/ROS 等独立许可。
- **核对范围：** 2026-12-30 双语 README、中文指南、ROS导航文档与任务消息/执行器、前端及后端源码、底盘应用及自有 my_app 文件、许可证、日志文件树；不含第三方内核/HAL 全量、CAD二进制和历史测试工程。2个 Python AST 通过；原始 TaskManager 用仅日志 mock 的8组队列断言通过，5个 JavaScript 文件 node --check 通过。未运行 ROS/硬件/前端完整依赖。
- **通读：** 已完成
- **范围说明：** 项目说明及上述自有核心源码范围；非全量仓库。

## 实现与边界

ROS Noetic + Vue 3 + Express + RT-Thread 4.1.1 STM32F407。前端直接向 /move_base_simple/goal 发单点，后端 /task_command 提交任务，通过 /move_base/result 成功/中止结果推进并发布 /task_status；Python运输只用 destinations[0]，选车不是 ROS namespace 自动切换。实际导航仍需外部 move_base/TF/定位/传感器，历史文档提供 TEB 与 Cartographer 设计配置，完整规划器另在 companion td3-hybrid-navigation，不能把文档参数当成性能。ROS串口 UART1 57600，cmd_vel → 队列/信号量 → 麦轮解算 → 每轮滤波增量PID/PWM；pid.c nominal 20ms（50Hz），mymain.cpp rosserial 100ms sleep（约10Hz或更慢，非实测）；vel_M1…M4 与 imu 发布。PID以 alpha=.2 低通、占空比死区及限幅处理。无新指令复用 last_speed_data，错误计数阈值>200 与注释1秒不一致，反馈异常处理路径不能视为已验证安全；应独立验证失联停车和数据新鲜度，未在真机试验。

日志文件树共34个 JSON，4个日期（1/12/10/11），不是任务成功次数。五类glTF为场景道具，机械设计在SOLIDWORKS CAD。登录只在浏览器处理，Express写接口无鉴权且跨域开放；README限定可信开发网络。无公开定位精度、任务成功率、通信抖动实测；未声称实车复现。
