# MarkFzp/mobile-aloha：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/MarkFzp/mobile-aloha
- **入库日期：** 2026-12-10
- **核对范围：** 固定提交下的 `README.md`、`LICENSE`、`CMakeLists.txt`、`package.xml`、`setup.py`、`launch/4arms_teleop.launch`、`aloha_scripts/constants.py`、`aloha_scripts/one_side_teleop.py`、`aloha_scripts/real_env.py` 与 `aloha_scripts/record_episodes.py`。
- **通读：** 已完成
- **核对的提交：** `0e403249c76054a68e757e590d4da4dba401c9e3`
- **README：** https://github.com/MarkFzp/mobile-aloha/blob/0e403249c76054a68e757e590d4da4dba401c9e3/README.md
- **维护方短描述：** Mobile ALOHA: Learning Bimanual Mobile Manipulation with Low-Cost Whole-Body Teleoperation
- **文档段落：** 入门指引、评测说明
- **核对结论：** 该仓库为 Mobile ALOHA 双臂移动操作硬件系统的遥操作与数据采集代码仓（基于 `tonyzhaozh/aloha` 派生），面向 Ubuntu 18.04/20.04 + ROS 1 Noetic，协同控制两台主臂（WidowX 250S）、两台从臂（ViperX 300S）、三路 RealSense/USB 相机及 AgileX Tracer 移动底盘（`pyagxrobots` / CAN）。系统通过 `launch/4arms_teleop.launch` 拉起四臂 Interbotix 驱动与相机节点，并由 `aloha_scripts/one_side_teleop.py` 与 `record_episodes.py` 封装的 `RealEnv` 采集主从关节位置、速度及多视角图像至 HDF5 格式数据集；模仿学习策略训练（ACT++）位于配套仓库 `MarkFzp/act-plus-plus`。仓库根目录 `LICENSE` 与 `setup.py` 声明 MIT 协议（`package.xml` 沿用上游标注 `BSD`）；本次仅完成静态源码与配置核对，未连接真实机械臂/底盘执行遥操作或录制测试。
- [launch/4arms_teleop.launch](https://github.com/MarkFzp/mobile-aloha/blob/0e403249c76054a68e757e590d4da4dba401c9e3/launch/4arms_teleop.launch)
- [aloha_scripts/real_env.py](https://github.com/MarkFzp/mobile-aloha/blob/0e403249c76054a68e757e590d4da4dba401c9e3/aloha_scripts/real_env.py)
- [aloha_scripts/record_episodes.py](https://github.com/MarkFzp/mobile-aloha/blob/0e403249c76054a68e757e590d4da4dba401c9e3/aloha_scripts/record_episodes.py)
- [aloha_scripts/one_side_teleop.py](https://github.com/MarkFzp/mobile-aloha/blob/0e403249c76054a68e757e590d4da4dba401c9e3/aloha_scripts/one_side_teleop.py)
