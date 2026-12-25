# Harmonic-Reasoning 独立实现

- **仓库：** <https://github.com/houlong-xiong/Harmonic-Reasoning>
- **固定提交：** <https://github.com/houlong-xiong/Harmonic-Reasoning/tree/e7fad6c82ab7f6182faee17579b5ec255ea7ae16>
- **维护者：** houlong-xiong，GitHub 建仓 2026-12-23，核对时 548 stars（累计值）。
- **概念来源：** <https://generalistai.com/blog/gen-0>（2025-11-04）；作者 README 明确非 Generalist AI 或 Physical Intelligence 官方项目。基座 openpi，README 声称基于 215abfb。
- **许可证：** Apache-2.0；Gemma 组件适用单独 LICENSE_GEMMA.txt，基座模型和训练数据另有许可。
- **核对范围：** 读取 README、docs/harmonic_reasoning.md、ROS2 README/main/env、rolling.py、streaming.py、harmonic_test.py、serve_policy.py、pi0_config.py、pi0_pytorch.py 的核心训练/推理函数、policy.py 的 harmonic 接口、Acone/Franka transforms、训练配置相关段、Gemma adaRMS 相关段、Websocket server、pyproject.toml 和许可证；复核 GEN-0 官方博客全文与表/图说明。未取得实际训练产物。
- **通读：** 已完成

## 源码运行边界

- 阶梯时间 harmonic_time 以 j//S 得到块号，tau=(k+1)/K，forward 构造 x_tau=tau*noise+(1-tau)*action、目标速度 noise-action；每 token 时间输入，pi05 由修改的 adaRMS 支持。块间因果 mask 默认关。JAX 路径显式拒绝 harmonic。
- 配置 pi05_harmonic_aloha/acone/franka H=50、K=5、S=10、模型 action_dim=32，分别 batch32/128/256、30k steps；repo_id 与权重路径为占位，须自己提供数据和训练所得 checkpoint。debug 配置 H10 K5 S2、batch2、10步是假数据。README 的8进程训练命令并非实际完成训练证据。
- rolling.HarmonicBuffer reset 从当前 pose（变换后的动作模型空间）加对应阶段噪声或纯噪声；K-1 次 warmup 丢弃首块，第 K 次吐 S 条动作。roll 把剩余块移左并添噪。hold 模式为初始化，不自动证明机械臂物理锁定。
- streaming.PolicySpec 每 worker 创建自己的 policy，torch multiprocessing spawn。VLM 把按层堆叠 K/V、pad mask、state 放队列，CUDA 进程间传输；DiT process 可将自身未用 VLM 权重置 meta。_poll_results 丢掉旧 episode seq 及不晚于当前 cache 的 capture_time，_submit 队列满尝试替换最旧排队请求；不保证每步都获得新观测。
- _sense_loop 周期 S/camera_fps；capture_time 在 get_observation 返回后记录，ROS2 环境用最新引用，不使用真实相机消息 header 时间或硬同步。_execute_loop 每 control period 从 FIFO pop，队空则不调用 apply_action，开始执行后累计 holds；不构成最大陈旧度门限或安全停机。DiT lead_steps=1，缓存重用、丢观测、embedding age、VLM/DiT 耗时被记录，没有公开 GPU/真机测量值。
- ROS2 Acone：三相机 resize 到 224×224，12 臂角+2夹爪，变成 [左臂6,左夹爪1,右臂6,右夹爪1]；模型空间补齐32，经输出裁前14。默认关节差分动作，输出用 prefix.state 还原绝对目标；滚动保留块没有另一次显式状态重基准步骤，需检验坐标变化与陈旧 cache。Franka 配置默认每腕9（xyz+欧拉角 sin/cos）加夹爪共20输出，非关节角。ROS2 main 默认 camera/control 30Hz、send150Hz 是重发最近目标，不等于策略推理或电机 PD。env.reset 清空命令，_send_loop 仅在命令非空发布；warmup 没有主动保持姿态命令的证据。
- serve_policy 识别 harmonic config 包装 HarmonicPolicy，WebSocket 每连接 reset，但同一 server 单一 policy 对象，不应当成多人会话隔离。客户端每次执行 S 个动作再请求；同连接用 harmonic_reset 复位。
- CPU 检查：本次从完整固定 streaming.py 通过 AST 提取原 _ActionQueue、_EpisodeStats、_Embedding、_poll_results、_submit，用标准库 queue.Queue 与 synthetic 值检验 FIFO/lead threshold、旧 episode 或迟到 cache 拒收、队列满替旧观察，检查通过；不是原完整 pytest 或真实 multiprocessing/CUDA IPC。云环境无 torch、transformers、jax，未执行 tiny model suite / GPU / ROS2。
- 上游 harmonic_test.py 包含配置验证、阶梯、per-position parity、training、Euler、block-causal、buffer、reset、robot transforms、CPU dummy 多 worker；未验证作者所谓 non-harmonic bit-identical 与上游逐权重数值等价。

## 对 wiki 的映射
- [Harmonic-Reasoning](../../wiki/entities/harmonic-reasoning.md)
- [GEN-0](../../wiki/entities/generalist-gen0.md)
