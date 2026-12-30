# newton-neural — FlashNeRD 实现与 Isaac Lab 3.1 集成

- **仓库：** [newton-physics/newton-neural](https://github.com/newton-physics/newton-neural)
- **固定源码：** [0973e30d15d09c9a16b89d6aeba30495f1c5395e](https://github.com/newton-physics/newton-neural/tree/0973e30d15d09c9a16b89d6aeba30495f1c5395e)，main 开发版本 0.2.0.dev0，非 Isaac Lab 3.1 的锁定 rc 版本。
- **机构：** Newton Developers / NVIDIA（论文）。
- **文档：** [Newton Neural](https://newton-physics.github.io/newton-neural/latest/index.html) · [Isaac Lab v3.1 NeRD](https://isaac-sim.github.io/IsaacLab/v3.1.0/source/how-to/neural_robot_dynamics.html)
- **许可：** Apache-2.0 代码，CC BY 4.0 文档；预览 API、checkpoint 兼容性可能变化。
- **核对范围：** 完整 README、架构、概览、性能、solver、coupling 及版本依赖，静态读取核心模型、接触编码、solver 入口与测试文件结构。111 个 Python 文件 AST 成功；直接加载原始 duration.py 执行 6 个时间步容差断言。环境无 torch/newton，未运行其完整测试、GPU、训练或真机；未获取具体发布图所用 checkpoint、原始 benchmark log。
- **通读：** 已完成
- **映射：** [FlashNeRD](../../wiki/entities/paper-flashnerd.md)

## 工程证据

- [BackboneFlash](https://github.com/newton-physics/newton-neural/blob/0973e30d15d09c9a16b89d6aeba30495f1c5395e/newton_neural/_src/backbones/flash.py)：默认 heads=8/head_dim=64/ffn_dim=1024/spans=(4,4,4,4)，R=13；两路分支共享一次输入投影和一次输出投影。论文表 I 为 [4,3,3,3] 十帧配置，勿混同默认值。
- [ContactEncoderSet](https://github.com/newton-physics/newton-neural/blob/0973e30d15d09c9a16b89d6aeba30495f1c5395e/newton_neural/_src/contacts/contact_set.py)：links<0 当 padding，投影前置零，softmax 后掩码，FP32 聚合，加 log1p(count)/log1p(capacity)。
- [SolverNeRD](https://github.com/newton-physics/newton-neural/blob/0973e30d15d09c9a16b89d6aeba30495f1c5395e/newton_neural/_src/solvers/solver_nerd.py)：先 require_frame_step，再核接触输入；读 state/control，sensor 更新，stepper 推断，write_state、eval_fk。其他物体不由该 solver 推进；接触反力估计非测力传感器真值。
- [SolverNeRDMuJoCo](https://github.com/newton-physics/newton-neural/blob/0973e30d15d09c9a16b89d6aeba30495f1c5395e/newton_neural/_src/solvers/solver_nerd_mujoco.py)：强制 PredictionFreeMotion 且 contact_input=None；写机器人自由加速度 buffer 后调用父 solver 解析接触和积分。仅固定基座；训练标签为 joint_qdd_free，不能使用已计入接触的增量替代。
- [duration.py](https://github.com/newton-physics/newton-neural/blob/0973e30d15d09c9a16b89d6aeba30495f1c5395e/newton_neural/_src/core/duration.py)：相对阈值 1e-6；实际运行原函数检验相同 20ms、20ms+1ns、20ms+1µs、5ms、1/240s 和对应正确步长，共 6/6。仅支持接口边界核验。
- README 当前分开报告 standalone 仿真步 FP16 约 30×、IEEE FP32 7–10×，端到端 PPO 2–3×；评估回报来自各自训练物理，切回 MJWarp 跟踪速度相近但摔倒率稍高。混合方案每步接近 MJWarp 成本，不保证提速。可微 rollout 与真实数据微调工具仍列 planned。
- Isaac Lab 3.1 文档：固定 checkpoint 与形态、drive gains、控制周期等契约。standalone 设 sim.dt 为录制的控制周期、decimation=1、num_substeps=1；混合保持物理子步，不能按 standalone 改。见 [已有版本化核查](../sites/isaac-lab-v310-release-renderers-nerd.md)。

## 2026-12-23 发布演示

- **团队原帖入口：** https://x.com/NVIDIARobotics/status/2135767393507098641
- **可读转存：** https://www.teapaw.org/NVIDIARobotics/status/2135767393507098641
- **官方 release：** https://github.com/isaac-sim/IsaacLab/releases/tag/v3.1.0
- 核对作者账号、日期、整条文字及发布 thread 上下文；原帖 X 直读未确认，依据转存正文。65536 并行环境的 PPO 训练吞吐量相对 MJWarp，ANYmal C 为 3.38×、Franka Reach 为 1.77×。原帖未披露硬件配置、原始绝对吞吐、重复数、策略成功率、数据采集及训练模型耗时；不是论文 §IV-B 16384 环境时间阈值，也不是真机。
