# Mehooz/vision4leg：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/Mehooz/vision4leg
- **入库日期：** 2026-12-10
- **核对范围：** `README.md`、`setup.py`、`starter/ppo_locotransformer.py`、`a1_hardware/execute_locotransformer.py`、`a1_hardware/control_loop_execution/main_executor.py`、`a1_hardware/control_loop_execution/rl_policy_wrapper.py`、`a1_hardware/control_loop_execution/trt_policy_wrapper.py`、`a1_hardware/convert_tensor_rt/convert_locotransformer_trt.py`（提交 `b8e33886143f94866320d1b362adc31b58d26b29`）。
- **通读：** 已完成
- **核对的提交：** `b8e33886143f94866320d1b362adc31b58d26b29`
- **README：** https://github.com/Mehooz/vision4leg/blob/b8e33886143f94866320d1b362adc31b58d26b29/README.md
- **维护方短描述：** Toolkit for vision-guided quadrupedal locomotion research
- **文档段落：** 仿真环境与任务、安装配置、RL 与 Visual-MPC 训练配置、评估脚本与 Unitree A1 实机部署
- **核对结论：** 该仓库为 ICLR 2022《LocoTransformer》与 IROS 2022《MMDR》（多模态延迟随机化）的官方 PyBullet 训练与 Unitree A1 实机部署代码库。仿真端基于 `setup.py` 编译 `mpc_osqp` C++ 扩展（含 OSQP、qpOASES 与 Motion Imitation 控制器），配合 `starter/ppo_locotransformer.py` 等脚本与 `config/rl/`、`config/mpc/` 配置通过 `torchrl`（`LocoTransformerEncoder`、`GaussianContPolicyLocoTransformer`、`PPO`）训练跨模态视觉运动策略。实机部署端通过 `a1_hardware/execute_locotransformer.py` 或 TensorRT 转换链（`convert_locotransformer_trt.py` + `TRTPolicyWrapper`）联合 `RobotController`（基于 `unitree_legged_sdk` 编译的 `robot_interface`）、`A1RealSense`（64x64 深度历史滑动窗口）与 `Executor` 在 A1 机器人上以 25/50 Hz 闭环执行。仓库根目录无独立 `LICENSE` 文件，`setup.py` 标注 `license='mixed'`（含 Apache 2.0 声明的 Motion Imitation 基座代码与第三方库）。
- [README.md](https://github.com/Mehooz/vision4leg/blob/b8e33886143f94866320d1b362adc31b58d26b29/README.md)
- [setup.py](https://github.com/Mehooz/vision4leg/blob/b8e33886143f94866320d1b362adc31b58d26b29/setup.py)
- [starter/ppo_locotransformer.py](https://github.com/Mehooz/vision4leg/blob/b8e33886143f94866320d1b362adc31b58d26b29/starter/ppo_locotransformer.py)
- [a1_hardware/execute_locotransformer.py](https://github.com/Mehooz/vision4leg/blob/b8e33886143f94866320d1b362adc31b58d26b29/a1_hardware/execute_locotransformer.py)
