# OpenMotion 官方源码
- **类型：** repo
- **URL：** https://github.com/Philip-Niu/OpenMotion
- **核对版本：** d13e33f4a00a74a9b6366a86a4d079888b54500c（0.4.11；论文注明 853d2d3，此次核对最新提交）
- **许可：** 核心 Apache-2.0，第三方模型/资产许可独立
- **核对范围：** README、plugin-contracts、benchmarks/six_tasks README/reproduce.py、runtime.py typed action/compatibility/RobotSession核心、两个reference recipe、CPU例程和Table6测试；未读取全部仓库、第三方控制器栈和GPU训练代码。
- **通读：** 未完成（以上核心已核读）
- **独立验证：** 直接运行 python benchmarks/six_tasks/reproduce.py，SHA256校验汇总数据，15配置90 cells 4500试验，全部行与论文表6一致；2项原作者回归通过。执行 examples/run_and_replay.py 成功，真实运行本地小型 MuJoCo fixture 两种子各13数组逐元素完全一致（MuJoCo3.11.0，NumPy2.6.0；非论文MuJoCo3.17.0环境，不含G1资产）。没有重跑4500试验或训练。
- **边界：** runtime.py通用 JointAction 支持position-offset/torque/velocity，专用可变阻抗须显式适配，文档拒绝任意混合传动。robot.dt不可在运行中修改；校验动作模式、精确顺序/命名子集、整数周期与观测schema。部分legacy mpc/cmaes注册名实际DCM派生，无在线MPC/搜索，不视为对应求解器。外部权重和模型未随仓库分发，原始逐回合轨迹缺失。90-cell聚合数据不能构造配对置信区间。
