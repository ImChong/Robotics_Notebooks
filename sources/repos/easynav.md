# EasyNavigation 官方源码和文档核对

- **代码：** https://github.com/EasyNavigation/EasyNavigation
- **官方组织：** https://github.com/EasyNavigation
- **项目与文档：** https://easynavigation.github.io/ · [0.5.0 架构](https://easynavigation.github.io/0.5.0/developer_guide/design.html) · [Safety](https://easynavigation.github.io/0.5.0/developer_guide/safety.html)
- **论文：** [EasyNav v1](https://arxiv.org/abs/2611.19894v1)
- **源码固定版本：** rolling HEAD 595ea396d242c9d114bdddaab9b867e1203249cd，最新可见 tag [0.5.2](https://github.com/EasyNavigation/EasyNavigation/tree/0.5.2) 对应 ac7c8d34f3d3af7b028efc9c6d334d842de1fd00。滚动分支与 tag 不同；论文评测使用0.4.0。
- **核对范围：** 根 README、LICENSE、全部13份 package.xml、官方0.5.0架构和安全文档关键段落、NavState/RTTFBuffer、SystemNode循环、ControllerNode与CommandGuard关键实现、官方测试文件及CI入口。未逐行通读全部源代码或每个插件文档，未运行ROS。
- **通读：** 未完成

## 图中文字的核查

- 2027-01-01 主仓 GitHub API 实测149 stars、25 forks；组织页不是单个仓库，不把所有项目聚合为主仓统计。图称4.8k/1.2k无主仓证据，标注v1.0.0亦非实际tag；旧 Sphinx 页面标题曾显示1.0.0 documentation，不代表代码发行版本。仓库全部13个package.xml均0.5.2、Apache-2.0，主仓 LICENSE亦Apache 2.0。
- 主仓源代码开放；[插件](https://github.com/EasyNavigation/easynav_plugins)、[NavMap](https://github.com/EasyNavigation/NavMap)、[GridMap栈](https://github.com/EasyNavigation/easynav_gridmap_stack)、[Gazebo PlayGrounds](https://github.com/EasyNavigation/easynav_playgrounds) 可独立查看，许可/版本须逐仓核对。本仓 README 列出 Rolling/Lyrical/Kilted/Jazzy/Humble CI 分支，不据此宣称当前所有环境都通过。
- 文档明确说不是认证的安全组件；外部独立安全通道负责 protective stop、SLS、E-stop、STO，不能用普通 ROS 速度控制替代；安全模式也不能凭声明获得 SIL/PL。当前版本提供超时、非有限速度指令防护、速度/加速度限制、心跳/指纹和运行状态监控，WCET分析尚未完成。

- 配套 [室内 testcase](https://github.com/EasyNavigation/easynav_indoor_testcase)（Apache-2.0）包含多组 Gazebo/机器人参数、launch 和地图；[室外 testcase](https://github.com/EasyNavigation/easynav_outdoor_testcase)（GPL-3.0）包含 Summit XL/GridMap 配置、地图与运行说明。组织下 easynav_experiments 主分支树未见可下载实验配置/结果，README 返回404；未确认论文表 III 的完整原始采样数据或 Nav2 参数对照已经公开。不要把这套 testcase 当作实验原始工件。

## 核心源码路径（固定 commit）

- [NavState.hpp](https://github.com/EasyNavigation/EasyNavigation/blob/595ea396d242c9d114bdddaab9b867e1203249cd/easynav_common/include/easynav_common/types/NavState.hpp)：字符串键+类型检查，单键互斥锁；get_safe<T>() 在锁内复制，get<T>() 返回引用，仅同线程确定无竞争时用，非跨键一致快照。论文抽象时间/帧契约由插件和具体消息落实，并非 get 自动检查所有时间戳。
- [RTTFBuffer.hpp](https://github.com/EasyNavigation/EasyNavigation/blob/595ea396d242c9d114bdddaab9b867e1203249cd/easynav_common/include/easynav_common/RTTFBuffer.hpp)：TFInfo读返回锁内快照，支持tf_prefix，map/odom/base等框架统一。当前rolling实现可选未来短外推，max_future_extrapolation_ns、窗口默认各50ms，0禁用未来外推；带timeout重载仍可能回退基类查询，不能泛称全部查询无等待。
- [SystemNode.cpp](https://github.com/EasyNavigation/EasyNavigation/blob/595ea396d242c9d114bdddaab9b867e1203249cd/easynav_system/src/easynav_system/SystemNode.cpp)：system_cycle_rt()先安全监控，再 sensors_node.cycle_rt→localizer_node.cycle_rt→controller_node.cycle_rt(两触发OR)→recovery_node.cycle_rt→publish_cmd_vel_rt；非RT sensors/localizer/maps/goal_manager/planner/recovery，目标 revision 而非客户端 timestamp 决定新目标触发。
- [ControllerNode.cpp](https://github.com/EasyNavigation/EasyNavigation/blob/595ea396d242c9d114bdddaab9b867e1203249cd/easynav_controller/src/easynav_controller/ControllerNode.cpp)：插件 internal_update_rt 更新 cmd_vel，仅新命令提案；publish_cmd_vel_rt 读安全通道、屏蔽非有限值、mux选取、CommandGuard监督、VelocitySmoother平滑和周期keepalive，安全通道停止时复位平滑器。
- [CommandGuard.cpp](https://github.com/EasyNavigation/EasyNavigation/blob/595ea396d242c9d114bdddaab9b867e1203249cd/easynav_controller/src/easynav_controller/safety/CommandGuard.cpp)：验证cmd_timeout/keepalive非负且有限，超时须大于实际配置周期，NaN/Inf 提案丢弃；没有新命令时以last_proposal时间判断超时并给零目标，而不是将旧值重复发布当做新控制。
- [测试](https://github.com/EasyNavigation/EasyNavigation/tree/595ea396d242c9d114bdddaab9b867e1203249cd/easynav_controller/tests)、[系统安全测试](https://github.com/EasyNavigation/EasyNavigation/tree/595ea396d242c9d114bdddaab9b867e1203249cd/easynav_system/tests)、[ROS workflow](https://github.com/EasyNavigation/EasyNavigation/blob/595ea396d242c9d114bdddaab9b867e1203249cd/.github/workflows/rolling.yaml) 存在。当地环境无 /opt/ros，未编译、未执行ROS测试；Python XML解析核对13/13包元数据，独立复算论文时延/CPU/内存降幅。无真实运动、无安全认证复现。
- [知识节点](../../wiki/entities/paper-easynav.md)；[论文归档](../papers/easynav-arxiv-2611-19894.md)。
