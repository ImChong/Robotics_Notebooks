# Rex-Gym 仓库

> 来源归档（repo）

- **标题：** Rex-Gym
- **类型：** repo
- **链接：** <https://github.com/nicrusso7/rex-gym>
- **入库日期：** 2026-11-01
- **线索来源：** [wechat_guyueju_quadruped_opensource_deep_dive_2026-11-01.md](../blogs/wechat_guyueju_quadruped_opensource_deep_dive_2026-11-01.md)（古月居转载，原作者敢敢AUTOHUB）
- **一句话说明：** Rex-Gym 是 3D 打印开源四足机器人 Rex 的 OpenAI Gym 训练环境集合：含 Rex URDF、PPO 学习智能体与训练 / 回放脚本，目标是仿真学到的策略无需再手调即可迁移到真机。
- **最近提交：** 2021-05-15
- **核查：** 仓库可达（`git ls-remote`，浅克隆读 README，不运行代码）
- **文章星标（文章表述）：** 1089
- **沉淀到 wiki：** [`wiki/entities/rex-gym.md`](../../wiki/entities/rex-gym.md)

## README 摘录（入库日人工阅读）

README 称仓库包含用于训练 Rex 的 Gym 环境、Rex URDF 模型、PPO 学习智能体与批量训练 / 策略回放 CLI；相关仓库 rexctl（控制 CLI）、rex-models（URDF 可视化）。

## 固定版本一手资料复核

- **源码快照：** [26663048](https://github.com/nicrusso7/rex-gym/tree/26663048bd3c3da307714da4458b1a2a9dc81824)。
- **通读：** 已完成
- **核对范围：** [README.md](https://github.com/nicrusso7/rex-gym/blob/26663048bd3c3da307714da4458b1a2a9dc81824/README.md)、[LICENSE](https://github.com/nicrusso7/rex-gym/blob/26663048bd3c3da307714da4458b1a2a9dc81824/LICENSE)、[setup.py](https://github.com/nicrusso7/rex-gym/blob/26663048bd3c3da307714da4458b1a2a9dc81824/setup.py)、[rex_gym/playground/trainer.py](https://github.com/nicrusso7/rex-gym/blob/26663048bd3c3da307714da4458b1a2a9dc81824/rex_gym/playground/trainer.py)，以覆盖本节点描述的功能边界为限；未构建、执行或连接设备。
- **许可核对：** 代码根许可证 Apache-2.0；外部硬件设计、模型和数据使用各自许可。
- **实现与复现边界：** 训练器导入 tensorflow.compat.v1，构造 Gym 环境和训练/评估图；这不是当前 Gymnasium 与 PyTorch 工作流的即插即用示例。回放内置策略不等于在新版环境重新训练或完成实机部署。
