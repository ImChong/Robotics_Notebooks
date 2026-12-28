# Isaac Lab exp/microduck：ToF navigation task and deployment

- **类型：** repo
- **链接：** [IsaacLab](https://github.com/isaac-sim/IsaacLab)
- **固定版本：** [802b8d5daa12b42c48ee205de506a07b08d412c1](https://github.com/isaac-sim/IsaacLab/tree/802b8d5daa12b42c48ee205de506a07b08d412c1)，2026-11-20，exp/microduck 分支实际 git ls-remote + shallow/filter sparse checkout。
- **许可：** 根 LICENSE BSD-3-Clause，具体资产、模型与依赖另行核对。
- **核对范围：** 实际源码 obstacle_avoidance_env_cfg.py、mdp/actions.py、sensors.py、nav_pad.py 的观测和速度映射、relay_on_duck.py 遥测、部署 README 与 test_nav_pad.py；19 个核心文件 AST 语法解析成功。未运行完整依赖训练。
- **通读：** 已完成

主要入口：source/isaaclab_tasks/isaaclab_tasks/contrib/microduck_obstacle/；scripts/deploy/microduck_tof_nav/。固定提交题为 Stream MicroDuck body state at the full 50 Hz in ToF navigation (#9107)。仿真 ActionTerm 冻结参数并使用 no_grad，处理残差、限幅、速度请求零值与传感器年龄。部署 Navigator.step 接收 1343 维、返回 3 维残差；tick 对最终命令进行限幅、可选手柄偏航覆盖、近距离平移刹车及陈旧状态停止。机器人 relay 不直接控制，padproxy 代理手柄到机器人已有 walking actor。README 明确手动模式可绕过避障和刹车。

实际执行：AST 提取原始 command_from_action、policy_joints、centre_min 与常量，使用 NumPy2.5.5，6/6 合成 CPU 断言通过（速度与侧向约束、陈旧/缺失/零请求停止三项、15→14 关节去除嘴、中心区域测距）。19 个核心文件语法解析通过。无 torch 环境；没有完整运行项目 test_nav_pad.py 或仿真、ONNX 网络/实际硬件，勿宣称训练复现。

- **对 wiki 的映射：** [Microduck 避障教程](../../wiki/entities/article-nvidia-microduck-obstacle-avoidance.md)
