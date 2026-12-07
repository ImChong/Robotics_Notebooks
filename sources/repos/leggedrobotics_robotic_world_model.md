# robotic_world_model（Isaac Lab 扩展：RWM / RWM-U）

> 来源归档

- **标题：** Robotic World Model Extension for Isaac Lab
- **类型：** repo（Isaac Lab 扩展 + MBRL 训练脚本）
- **组织：** ETH Zurich — Robotic Systems Lab（RSL）/ Learning & Adaptive Systems（LAS）等（README 署名）
- **代码：** <https://github.com/leggedrobotics/robotic_world_model>
- **配套算法库：** model-based [RSL RL](https://github.com/leggedrobotics/rsl_rl_rwm)（README 要求替换 Isaac Lab 自带的 `rsl_rl_lib`）
- **论文 / 项目页：**
  - RWM：[arXiv:2501.10100](https://arxiv.org/abs/2501.10100)，[项目页](https://sites.google.com/view/roboticworldmodel/home)
  - RWM-U：[arXiv:2504.16680](https://arxiv.org/abs/2504.16680)，[项目页](https://sites.google.com/view/uncertainty-aware-rwm)
- **入库日期：** 2026-05-17
- **最后更新：** 2026-12-07
- **核对范围：** 2026-12-07 通读 `leggedrobotics/robotic_world_model` v2.0 `README.md` 与核心源码（`scripts/train_offline.py`、`src/robotic_world_model/tasks/velocity/rwm.py`、`rwm_cfg.py`、`envs/dataset_env.py`、`envs/visualize_env.py`、`rsl_rl/rwm_cfg.py`、`anymal_d/flat_env_cfg.py`、`anymal_d/agents/rsl_rl_rwm_cfg.py`、`g1/agents/rsl_rl_rwm_cfg.py`）、配套仓 `leggedrobotics/rsl_rl_rwm`（`README.md`、`rsl_rl/algorithms/mbpo_ppo.py`、`rsl_rl/extensions/recurrent_dynamics.py`），并通读两篇一手论文全文：`arXiv:2501.10100v5`（RWM，21 页 §1–6 与附录 A.1–A.5）及 `arXiv:2504.16680v3`（RWM-U，20 页 §1–7 与附录 A.1–A.6）。未安装 Isaac Lab 运行 GPU 训练或下载 LFS 权重/数据。
- **通读：** 已完成
- **一句话说明：** 在 **Isaac Lab** 上实现 **Robotic World Model（RWM）** 与 **Uncertainty-Aware RWM（RWM-U）** 的参考管线：Phase 1 在仿真中边训 PPO 边拟合集成循环世界模型；Phase 2 支持 **在线想象**（`MBPO-PPO`，仅用少量仿真环境继续刷新世界模型）与 **纯离线想象**（`scripts/train_offline.py` + `DatasetEnv` 回放 CSV + 5 成员集成不确定性惩罚 `MOPO-PPO`），并提供仿真与自回归预测对比可视化 `Visualize` 任务。
- **沉淀到 wiki：** [Robotic World Model（ETH RSL，RWM / RWM-U）](../../wiki/entities/robotic-world-model-eth-rsl.md)

---

## 源码与版本演进归纳（v2.0 主线 vs v1.0 legacy）

1. **v2.0（2026-12-07，当前默认分支）：**
   - **环境与许可：** Isaac Lab **3.1.0**（默认 Newton 物理后端，`IsaacSim 6.2.0` 与 PhysX 为可选 extra）、Python **3.12**、**BSD-3-Clause** 许可（源码头与 README 徽章）；使用 `uv sync` 安装并与并列克隆的 `IsaacLab`、`rsl_rl_rwm` 通过 `[tool.uv.sources]` 可编辑关联；预训练权重与演示 CSV 通过 Git LFS 管理。
   - **任务注册（ANYmal D 与 Unitree G1）：** `RoboticWorldModel-Velocity-Flat-<Robot>-WorldModel`（Phase 1，4096 仿真环境训 PPO 并拟合世界模型）、`...-Imagination`（Phase 2，ANYmal D 仅 10 环境 / G1 仅 1 环境 + `num_imagined_envs=8192` 想象环境）、`...-Visualize`（`ManagerBasedVisualizeEnv` 成对展示绿色仿真机器人与红色自回归预测机器人，重置后前 `history_length-1` 步黄色跟随）。
   - **核心算法实现（`rsl_rl_rwm`）：** `RecurrentWorldModel` 采用 2 层 256 维 GRU 骨干 + `ensemble_size` 个残差均值/对数标准差 MLP 头（128 维 ReLU）+ 事件标签头；`RecurrentDynamics.step` 为每条想象轨迹随机绑定 1 个集成成员滚动，并用 `means.std(dim=0).sum(dim=-1)` 作为认识不确定性输出，同时以 `state_bound_margin` 限制预测状态不得超出回放范围太远；`MBPOPPO` 在 `update()` 中将奖励加上 `uncertainty_penalty_weight * uncertainty`（离线配置为负值，如 ANYmal D `-0.02`、G1 `-0.001`）。
   - **离线入口与数据格式：** `scripts/train_offline.py` 用 `DatasetEnv` 读取 `state_action_data_0.csv`（10000 步记录：`state + action + labels`）分 100 段并行回放，`use_real_rollouts=False`、`num_updates=0`、`ensemble_size=5` 冻结世界模型训练策略。
2. **v1.0（2025-11-24，保留于 `legacy` 分支）：** 面向 Isaac Lab 2.1/2.2 + Isaac Sim 4.5.0 + Python 3.10 + MIT 许可，任务名形如 `Template-Isaac-Velocity-Flat-Anymal-D-{Init,Pretrain,Finetune,Visualize}-v0`，离线入口位于 `scripts/reinforcement_learning/model_based/train.py`。

---

## 一手论文全文核对要点（RWM & RWM-U）

1. **RWM（`arXiv:2501.10100v5`，2025-12-14，21 页）：**
   - **双自回归机制（§3.2, Fig. 2, Fig. S6）：** 内层自回归在历史窗 $M=32$ 步内逐帧更新 GRU 隐状态；外层自回归将预测窗 $N=8$ 步的自有预测观测 $o'_{t+k}$（经重参数化）与特权监督量（如膝/足接触、基座终止或 G1 足高/足速）回灌输入，最小化衰减多步预测误差（$\alpha=1.0$）。附录 A.4.1 热力图验证 $N=1$（Teacher-Forcing）虽并行快但长程自回归误差显著更高（RWM-AR 全面优于 MLP、RSSM、Transformer 与 RWM-TF）。
   - **MBPO-PPO 与对比结果（§4.4, Table 1）：** 在 $T=100$ 步想象中优化 3 层 128 维 ELU PPO 策略并零样本部署到 ANYmal D 与 Unitree G1 真机；SHAC 因接触不连续动力学梯度噪声发散，DreamerV3 仅部分收敛均未能上真机；Table 1 中 RWM 预训练用 6M 状态转移（50 min）+ MBPO-PPO（5 min）在真机跟踪奖励达 `0.90 ± 0.04`，与 250M 步高保真仿真 PPO（`0.90 ± 0.03`）持平。
   - **局限（§5, A.4.3–A.4.4）：** 预训练对足式不连续动力学仍必须；直接真机在线微调平均发生 >20 次碰撞跌倒，且缺自动复位与真机特权接触测量，故论文用单仿真域偏移近似真机约束。
2. **RWM-U（`arXiv:2504.16680v3`，2026-01-08，20 页）：**
   - **不确定性解耦与 MOPO-PPO（§4.1–4.2, Eq. 3–5）：** 共享双层 GRU（256, 256）接 $B=5$ 个自助集成 MLP 头，各自预测高斯分布；集成成员自身方差刻画**偶然不确定性**，集成均值间离散度刻画**认识不确定性**，用于惩罚长程（$T=100$）想象奖励 $\tilde{r} = r - \lambda u$。
   - **惩罚强度与离线数据配比实验（§5.1–5.4, Table 1）：** $\lambda \le 0.5$（如 $0.2$）会导致策略利用幻觉而在真机失稳碰撞；$\lambda \ge 2.0$ 过度保守原地不动；论文校准 $\lambda=1.0$ 在 ANYmal D 与 Unitree G1 稳定跟踪。真机混合实验中，仅用 1M 离线仿真达 `0.82 ± 0.02`；**800K 仿真 + 200K 真机**达最优 **`0.91 ± 0.03`**（超越原采集策略 `0.79 ± 0.02` 与纯仿真在线无模型 PPO `0.88 ± 0.01`）；而 **400K 仿真 + 600K 真机**反降至 `0.59 ± 0.04`，因安全采集的真机轨迹缺乏跌倒与边界恢复样本。
   - **局限（§6, A.5）：** 离线策略上限受数据集覆盖边界约束；真机安全轨迹缺乏高风险转移，仍需高多样性仿真数据互补。

---

## 与本仓库知识的关系

| 主题 | 关系 |
|------|------|
| [Model-Based RL](../../wiki/methods/model-based-rl.md) | 显式 **学习动力学 + 在想象中训练策略** 的 MBRL 工程锚点；与 Dreamer 系（潜空间 RSSM）并列但此处强调 **状态/特权头监督的 RNN 集成动力学** 与 **在线 / 离线想象** 两分支 |
| [Isaac Gym / Isaac Lab](../../wiki/entities/isaac-gym-isaac-lab.md) | 作为 **Isaac Lab 扩展** 安装与任务注册；版本需与 README 徽章对齐 |
| [Generative World Models](../../wiki/methods/generative-world-models.md) | 同名「世界模型」但本线聚焦 **低维状态–动作神经模拟器** 服务 MBRL，而非像素视频生成式世界模型 |
| [ANYmal](../../wiki/entities/anymal.md) | 参考实现平台为 **ANYmal D** 平地速度跟踪任务族 |

---

## 对 wiki 的映射

- 新建/主挂 **`wiki/entities/robotic-world-model-eth-rsl.md`**：合并叙述 RWM 与 RWM-U、完整扩展与 **Lite** 仓的分工、流程图与论文链接。
- 轻量交叉更新 **`wiki/methods/model-based-rl.md`**、**`wiki/methods/generative-world-models.md`**、**`wiki/entities/isaac-gym-isaac-lab.md`**、**`index.md`**、**`sources/README.md`**。

---

## 外部参考（便于复核）

- Li et al., *Robotic World Model: A Neural Network Simulator for Robust Policy Optimization in Robotics*, [arXiv:2501.10100](https://arxiv.org/abs/2501.10100)
- Li et al., *Uncertainty-Aware Robotic World Model Makes Offline Model-Based Reinforcement Learning Work on Real Robots*, [arXiv:2504.16680](https://arxiv.org/abs/2504.16680)
- [leggedrobotics/robotic_world_model（GitHub）](https://github.com/leggedrobotics/robotic_world_model)
