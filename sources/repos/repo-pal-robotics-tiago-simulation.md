# pal-robotics/tiago_simulation：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/pal-robotics/tiago_simulation
- **入库日期：** 2026-12-10
- **核对范围：** README.md 全文以及 tiago_gazebo 主启动脚本的公开仿真、导航、规划和生成配置。
- **通读：** 已完成
- **核对的提交：** `43cb13f383216c4a36210374ebffe220f6c9469d`
- **README：** https://github.com/pal-robotics/tiago_simulation/blob/43cb13f383216c4a36210374ebffe220f6c9469d/README.md
- **文档段落：** 入门指引
- **核对结论：** 这是 PAL Robotics 的 TIAGo ROS 2 Humble 仿真启动仓，模型、控制和示例依赖其他包，不是单仓可直接运行的仿真器。启动文件启用模拟时钟、构造资源路径并包含 Gazebo world，随后声明生成机器人与 bringup；导航和 MoveIt 分别由开关启用，公开导航路径才传入相应公开仿真配置。README 推荐 Cyclone DDS 是其环境观察而非所有部署硬性要求。启动图描述 include 和条件，不保证节点就绪顺序；未启动 Gazebo。
- [tiago_gazebo/launch/tiago_gazebo.launch.py](https://github.com/pal-robotics/tiago_simulation/blob/43cb13f383216c4a36210374ebffe220f6c9469d/tiago_gazebo/launch/tiago_gazebo.launch.py)
