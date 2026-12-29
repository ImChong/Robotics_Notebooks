# AlphaNIST：Isaac Lab v3.1 的 NIST 训练实现

- **链接：** <https://github.com/isaac-sim/IsaacLab/tree/ea68a5be7af4e4bc6d8f9d8d24f51c2a189af278/source/isaaclab_tasks/isaaclab_tasks/contrib/nist>
- **版本：** Isaac Lab v3.1.0，提交 ea68a5be7af4e4bc6d8f9d8d24f51c2a189af278，2026-12-29 核查。
- **论文：** <https://arxiv.org/abs/2610.13354v1>
- **核对范围：** contrib/nist 的入口、config/__init__.py、nist_env.py、nist_env_cfg.py、nist_reset_env_cfg.py、mdp/rewards.py、config/agents/rsl_rl_ppo_cfg.py；Web Demos HTML 可访问，未运行策略、未完整审核所有依赖模块。
- **通读：** 已完成
- **许可：** 核对的 NIST Python 源文件 SPDX-License-Identifier BSD-3-Clause；不等同所有模型、资产许可。

官方目录 __init__.py 明示适配自 AlphaNIST 和 SGS 论文。config/__init__.py 注册 IsaacContrib-NIST-Franka，指向 NISTEnv + NISTPPORunnerCfg。入口为 uv run isaaclab train --rl_library rsl_rl --task IsaacContrib-NIST-Franka。

NISTEnv 的 step 包含 action/reward/observation 非有限值检查，异常环境独立恢复，最多三次 reset 并保留健康环境 observation history；异常行 reward 清零、terminated True。训练配置 14 s episode、0.04 s 控制步、4 decimation、0.01 s sim dt、Newton MJWarp 8 substeps；相对关节目标和二值夹爪，成功函数为 orientation_aligned & position_centered & z_distance_reached，success_threshold=.001，权重 25，另带动作与力矩成本。变体采样器使用 BalancedVariantScoreCfg、state_table_size=8192、success history 50；play_mode 改 uniform 采样。RSL-RL runner 32 steps/env、最大 50000 iterations、SimBa actor/critic hidden 256、2 blocks、5 epochs、4 minibatches。以上是发行默认值，不是原论文训练配方复现报告。

官方浏览器演示入口 <https://isaac-sim.github.io/IsaacLab-Web-Demos/?demo=alphanist> HTTP 200，页面声明本地浏览器推理与 Newton WASM，未实际调用 demo。未证明十对装配的完整论文环境、训练策略权重或数据均可用。

## 对 wiki 的映射

- [AlphaNIST](../../wiki/entities/paper-alphanist.md)
