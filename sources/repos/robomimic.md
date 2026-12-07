# robomimic 官方代码仓库

- **标题：** robomimic
- **类型：** repo
- **链接：** https://github.com/ARISE-Initiative/robomimic
- **项目主页：** https://robomimic.github.io/
- **官方文档：** https://robomimic.github.io/docs/
- **主论文：** [What Matters in Learning from Offline Human Demonstrations for Robot Manipulation](https://arxiv.org/abs/2108.03298)（CoRL 2022）
- **入库日期：** 2026-10-17
- **核查日期：** 2026-12-07
- **核对范围：** 核对 `ARISE-Initiative/robomimic@d309eae` 仓库 `README.md`、`docs/introduction/{overview,getting_started,implemented_algorithms}.md`、`docs/datasets/robomimic_v0.1.md`、`docs/modules/{overview,dataset,algorithms}.md`，以及核心源码 `robomimic/scripts/{train.py,run_trained_agent.py}`、`robomimic/algo/{algo.py,bc.py,diffusion_policy.py}`、`robomimic/utils/{train_utils.py,file_utils.py,env_utils.py,dataset.py}`、`robomimic/envs/env_robosuite.py`。
- **通读：** 已完成
- **一句话说明：** 用统一数据与训练接口研究机器人示范学习和离线强化学习的模块化框架，包含示范数据集、BC/序列/扩散策略与离线 RL 算法。
- **许可：** MIT（以仓库 `LICENSE` 为准）
- **开源状态：** 已开源 — 官方仓库提供完整训练与评测脚本、配置模板、示例与 Dockerfile；官方文档含安装、数据下载、模块说明与论文复现流程。
- **版本与架构核对（截至 `v0.5.0` / `d309eae`）：**
  - **版本演进**：`v0.3.0` 新增 `BC-Transformer`、`IQL` 与 DeepMind `mujoco` Python 绑定；`v0.3.1` 支持深度图观测；`v0.4.0` 升级至 `robosuite v1.5.1` 并将仿真数据集迁移至 Hugging Face（`amandlek/robomimic`）；`v0.5.0`（2025-06-20）新增 `DiffusionPolicyUNet`（`algo/diffusion_policy.py`，需 `diffusers==0.11.1`，将 `obs_encoder` 的 BatchNorm 替换为 GroupNorm 以适配 EMA）、多数据集训练与语言条件策略（`LANG_EMB_OBS_KEY`）。
  - **核心模块化接口**：`SequenceDataset`（`utils/dataset.py`）支持 `seq_length` / `frame_stack` 子序列切片、三种内存缓存模式（`all` / `low_dim` / `None`）及 `filter_by_attribute` 轨迹切分；`algo_factory`（`algo/algo.py`）通过 `@register_algo_factory_func` 将配置映射为具体算法类；`train.py` 读取 HDF5 环境元数据并调用 `TrainUtils.load_data_for_training` 驱动训练与周期性 rollout，`run_trained_agent.py` 通过 `FileUtils.policy_from_checkpoint` 与 `env_from_checkpoint` 载入 `RolloutPolicy` 评估或写回新数据集。
  - **复现提醒**：CoRL 2021 原始数据集基于旧版 `mujoco-py` 的 `robosuite offline_study` 分支；`v0.4+` 提供的 `v1.5` 数据集基于 `robosuite v1.5.1`（DeepMind `mujoco`），官方明确提醒学习结果不保证与旧分支逐项完全一致（如需精确复现论文环境需切回 `robomimic v0.2.0`）。

## 对 wiki 的映射

- [robomimic 框架实体](../../wiki/entities/robomimic.md)
- [官方研究页](../sites/robomimic.md)
- [主论文归档](../papers/robomimic_arxiv_2108_03298.md)
- [模仿学习](../../wiki/methods/imitation-learning.md)
- [强化学习](../../wiki/methods/reinforcement-learning.md)
