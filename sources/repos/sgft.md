# SGFT：仿真价值引导真机微调 源码发布

- **代码：** https://github.com/WEIRDLabUW/sgft
- **固定版本：** [e5e30ef6a66025d2345d279564b526edc95cc806](https://github.com/WEIRDLabUW/sgft/tree/e5e30ef6a66025d2345d279564b526edc95cc806)
- **论文：** https://arxiv.org/abs/2502.02705v1
- **项目：** https://weirdlabuw.github.io/sgft/
- **核对范围：** README、实际训练/控制入口及核心调用；未运行GPU仿真或真机。
- **通读：** 已完成
- **核对日期：** 2026-12-29

## 运行入口

tdmpc2/train.py 初始化 make_env、TDMPC2、Buffer、Logger 并 OnlineTrainer.train；启用 sgft 时 OnlineTrainer 另建 base_agent 并 load(sgft_checkpoint)，env.step 后用基座 encode/pi/Q 得到当前与下一状态范数匹配的 detached value，加到 reward 后保存 TensorDict；agent.update(buffer) 更新新策略。公开代码的 trainer 初始化未将同一预训练权重自动载入新 agent，基座 checkpoint 供塑形，因此应检查论文初始化与发版脚本差别。

## 发布边界

官方 MIT 代码只演示 DMC sim-to-sim TD-MPC2；不是论文真实FR3的完整源码，SAC真机版本及具体权重未见发布。代码默认配置 horizon=3；论文 MPC 实验 H=4，不可将配置直接当作复现实验。实际奖励依赖对象姿态或位置，不是从任意原始RGB直接学奖励。

- [论文](../papers/sgft.md) · [详情](../../wiki/entities/paper-sgft.md)
