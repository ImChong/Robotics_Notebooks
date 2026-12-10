# amazon-far/forget-me-not 官方源码

- **类型：** repo
- **代码：** <https://github.com/amazon-far/forget-me-not>
- **核对提交：** [`b67573abc67d362c0c9d98946bd89760e75906ff`](https://github.com/amazon-far/forget-me-not/commit/b67573abc67d362c0c9d98946bd89760e75906ff)
- **许可：** Apache-2.0；BONES-SEED 单独授权。
- **项目页：** [官网](https://forget-me-not-rl.github.io/)｜[归档](../sites/forget-me-not.md)
- **论文：** [arXiv](https://arxiv.org/abs/2612.12774v1)｜[归档](../papers/forget-me-not-arxiv-2612-12774.md)

## 核对的公开路径

- [安装](https://github.com/amazon-far/forget-me-not/blob/b67573abc67d362c0c9d98946bd89760e75906ff/scripts/install.sh)：初始化 Holosoma，覆盖指定文件并应用 MuJoCo Warp 补丁。
- [训练入口](https://github.com/amazon-far/forget-me-not/blob/b67573abc67d362c0c9d98946bd89760e75906ff/experiments/run.py)：读入 YAML、按任务补默认项；默认 Warp，调用 `train_jax_env`。
- [JAX trainer](https://github.com/amazon-far/forget-me-not/blob/b67573abc67d362c0c9d98946bd89760e75906ff/forget_me_not/algorithms/ppo/jax_env_trainer.py)：按设备构建 JIT 或 pmap 采集与更新，训练过程中保存模型。
- [踏石配置](https://github.com/amazon-far/forget-me-not/blob/b67573abc67d362c0c9d98946bd89760e75906ff/configs/stones/fgn.yaml)：8192 环境、每轮 512 步；策略 50 Hz，记忆每 5 步更新，200 项中 40 项为最近窗口。
- [踏石评估](https://github.com/amazon-far/forget-me-not/blob/b67573abc67d362c0c9d98946bd89760e75906ff/experiments/eval.py)：支持本地模型或有权限的 W&B URI，加载保存的实验配置，按课程等级输出 JSON。不是对跟踪表 I 的真机复测。
- 另有 `configs/stones_box/fgn.yaml` 与 `configs/tracking/fgn.yaml`；后者需设置 `HOLOSOMA_BONES_ROOT`。未执行安装、训练或部署。

对应 [Forget-Me-Not](../../wiki/entities/paper-forget-me-not.md)。
