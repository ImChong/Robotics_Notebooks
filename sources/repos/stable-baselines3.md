# Stable-Baselines3

> 来源归档（Humanoid Motion Intelligence 开源项目主表）

- **标题：** Stable-Baselines3
- **类型：** repo
- **技术路线分组：** 工程与实机部署
- **链接：** https://github.com/DLR-RM/stable-baselines3
- **入库日期：** 2026-07-30
- **一句话说明：** 提供经过测试的常用深度强化学习算法、Gymnasium接口和标准化训练API，便于快速建立非机器人专用对照；在人形项目中更适合验证算法假设和小规模环境，而非替代专用并行训练栈。
- **开源状态（据主表）：** 已开源（以官方仓库 README 为准）
- **策展入口：** [开源项目主表](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E5%BC%80%E6%BA%90%E9%A1%B9%E7%9B%AE%E4%B8%BB%E8%A1%A8.md)
- **沉淀到 wiki：** 是 → [`wiki/entities/stable-baselines3.md`](../../wiki/entities/stable-baselines3.md)
- **通读：** 已完成
- **核对范围：** [官方 README 全文](https://github.com/DLR-RM/stable-baselines3/blob/95a40163c78037363c0390263869236a85814dc8/README.md)；对照官方 VecEnv 说明与 PPO 训练入口。

## 为什么值得保留

主表将该项列为人形运动智能六条路线之一的工程/研究入口；本库为其建立独立详情节点，便于选型与交叉引用，而不镜像主表全文。

## 对 wiki 的映射

- [Stable-Baselines3](../../wiki/entities/stable-baselines3.md)
- [Humanoid Motion Intelligence](../../wiki/entities/humanoid-motion-intelligence.md)

## 2026-12-07 一手资料复核

该提交要求 Python 3.11+、PyTorch 2.8+；基础安装与用于 Atari、TensorBoard 等的额外依赖分开。核心库提供 PPO、A2C、DQN、SAC、TD3、DDPG 等实现，Recurrent PPO 和 Maskable PPO 位于 SB3-Contrib，调参及基准脚本位于 RL Zoo。官方 CartPole 例程用普通 Gymnasium 环境构造 PPO，再通过算法实例取得会自动重置的 VecEnv；VecEnv 的 step 是四元组，结束时返回的观测已是下一回合首个观测，终止观测另在 info 中。这是 API 契约核对，不是人形训练复测。
