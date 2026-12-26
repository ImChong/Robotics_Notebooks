# Skydive-Humanoid：人形机器人机载视觉、状态与触觉驾驶舱

- **类型：** repo
- **入库日期：** 2026-12-26
- **项目页：** https://shengqianchen.github.io/Skydive-Humanoid/
- **代码：** https://github.com/ShengqianChen/Skydive-Humanoid
- **核对范围：** 项目页 HTML 与固定提交 a60710950c8411e6a84fbc8e4776c0219d756720 README、README_REAL_ROBOT 全文，server.py、real_controller.py、real_hardware/anchor_zmq_bridge.py、dex_hand_driver.py 的接口、许可及运行入口静态核对。原视频入口可见，未独立播放。
- **通读：** 已完成
- **知识页：** [独立详情节点](../../wiki/entities/skydive-humanoid.md)

## 原文核对与证据

机构标识 CASIA、SKL-MAIS、BIGAI。G1 29关节本体状态/IMU 作为视觉化 HUD，头部 RGB-D 与 BrainCo Revo2Touch 指尖反馈供智能体判断；Anchor 1 50Hz，独立 C++ TensorRT 500Hz DDS 电机写入，Web 进程仅 ZMQ 姿态请求，Safe Mode 将生命周期权限交人工终端。README 旧说明 sdk_high/anchor1_low 与当前 anchor1_zmq 默认路线分别记录，不混为同一硬件实验。项目页真机 G1 单段 1× 3:26 瓶子放盘；H2 双 Sharpa 58DoF 另分支为 Isaac Lab2.3/MuJoCo3.5 仿真，14DoF QP-IK，3× RGB-D，作者脚本 sanity 2/2、3/3 seeds 不等于真实机器人成功率。

源码 server.py do_POST /api/action→worker.call(perform)，/api/operator token 校验，实机默认禁止网页生命周期/阻尼急停；非同一控制模式的急停策略不能照搬。README 明示真实深度噪声/操作风险；独立人类监管仍不可缺。Apache2.0 主代码，dex-skydive 模块 MIT，Anchor1 打包 ONNX CC BY-NC4.0，外部模型另查许可。

## 对 wiki 的映射

- [独立项目页](../../wiki/entities/skydive-humanoid.md)：Skydive-Humanoid 用网页呈现 G1 机载 RGB-D、本体状态与 Revo2Touch 指尖反馈，并通过 Anchor 1 和独立执行进程实现高层操控。
