# Structuring Robotic Harnesses Through Adversarial and Collaborative Play：源码

- **类型：** repo
- **论文：** [arXiv:2611.37676v1](https://arxiv.org/abs/2611.37676v1)
- **项目页：** https://rally-robot.github.io/
- **代码：** https://github.com/rally-robot/rally
- **固定提交：** [ef408185f9d91c0c15fe556cfd8f7b649637c57f](https://github.com/rally-robot/rally/tree/ef408185f9d91c0c15fe556cfd8f7b649637c57f)

## 核对的入口与发布边界

代码为 Apache-2.0，所附 ASPIRE、GaP、基准子模块、第三方资产及门控权重各有授权。
- [官方安装说明](https://github.com/rally-robot/rally/blob/ef408185f9d91c0c15fe556cfd8f7b649637c57f/docs/installation.md)列出 GPU、模型密钥和服务。
- 对抗入口：experiments/libero/scripts/run_alice_aspire.sh → rally.loop → bank.run → Alice 场景实例化与筛选 → 后端 repair → 新旧布局复评与回退。
- 协作入口：experiments/libero/coach/gpu_job.sh；Franka 入口另见 harnesses/real_robot/README.md。
- 冻结程序 quick start 仍依赖对应环境和感知服务，不发语言模型调用；优化阶段需模型额度。

[论文归档](../papers/rally.md) · [项目页归档](../sites/rally.md) · [独立详情](../../wiki/entities/paper-rally.md)
