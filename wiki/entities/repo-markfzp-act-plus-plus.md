---
type: entity
status: complete
project_id: repo-markfzp-act-plus-plus
updated: '2026-12-10'
tags:
- repo
- github
summary: MarkFzp/act-plus-plus 是 Mobile ALOHA 的模仿学习与共训练代码库，整合 ACT（含可选 VQ 与潜变量先验）、Diffusion Policy、CNNMLP、VINN 及 MuJoCo 仿真基准与底盘执行器网络。
code: https://github.com/MarkFzp/act-plus-plus
repository_owner: MarkFzp
original:
- ../../sources/repos/repo-markfzp-act-plus-plus.md
sources:
- ../../sources/repos/repo-markfzp-act-plus-plus.md
related:
- ../methods/imitation-learning.md
- ../methods/robotic-manipulation-systems.md
---

# act-plus-plus 仓库详情 | MarkFzp/act-plus-plus

## 一句话定义

`MarkFzp/act-plus-plus` 是 Mobile ALOHA 移动双臂操作项目的模仿学习参考实现，在原始 ACT（Action Chunking with Transformers）基础上扩展了协同训练（co-training）、Diffusion Policy、VINN、VQ 潜变量建模及底盘执行器网络。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| ACT | Action Chunking with Transformers | 基于 CVAE 与 DETR Transformer 一次预测整段动作序列的模仿学习策略 |
| VINN | Visual Imitation through Nearest Neighbors | 基于视觉特征近邻检索的非参数模仿学习基线，对应 `vinn_*.py` 脚本 |
| DDIM | Denoising Diffusion Implicit Models | `DiffusionPolicy` 推理阶段使用的去噪扩散隐式采样调度器 |
| VQ | Vector Quantization | 矢量量化潜变量选项，可与 `Latent_Model_Transformer` 配合建模多模态动作分布 |

## 为什么重要

在移动端双臂遥操作场景中，仅靠静态桌面示教往往不足以覆盖全身协调与移动基座动力学差异。`act-plus-plus` 将多任务/静态 ALOHA 与移动 ALOHA 的数据加载、图像压缩预处理、三类主流策略（`ACT`、`Diffusion`、`CNNMLP`）以及移动底盘执行器建模整合到同一轻量代码骨架中，是 ALOHA/Mobile ALOHA 生态中最常用的训练与对比基准之一。

## 核心机制与资料入口

- **多策略统一接口（`policy.py`）**：`ACTPolicy` 封装改自 DETR 的 CVAE + Transformer（4 层编码器、7 层解码器、8 注意力头），以 L1 重建损失加 KL（或 VQ 离散码本差异）损失训练；`DiffusionPolicy` 使用每路相机独立的 `ResNet18Conv`（BN 替换为 GN）+ `SpatialSoftmax` 提取特征，与 14 维本体状态拼接后驱动 `robomimic` 的 `ConditionalUnet1D` 和 `DDIMScheduler`（训练 50 步、`EMAModel` 平滑）；`CNNMLPPolicy` 提供单步回归基线。
- **训练、评测与协同数据管道（`imitate_episodes.py`、`constants.py`）**：`main()` 按任务前缀 `sim_` 或 `'all'` 选择 `SIM_TASK_CONFIGS` 或 `aloha_scripts.constants.TASK_CONFIGS`，构建 16 维动作输出（双臂 14 维 + 移动底盘线速度/角速度 2 维）；评测阶段 `eval_bc()` 支持 `--temporal_agg` 时序集成与可选的 `ActuatorNetwork`（由 `train_actuator_network.py` 训练的 3 层 Transformer 底盘响应模型）。
- **仿真、预处理与检索基线**：`sim_env.py` 与 `ee_sim_env.py` 基于 `dm_control` 和 MuJoCo (`assets/*.xml`) 实现 50 Hz（`DT = 0.02`）的双臂方块传递（`TransferCubeTask`）和插孔（`InsertionTask`）任务；`compress_data.py` 支持对 HDF5 图像帧做 JPEG 压缩与首集视频预览；`vinn_cache_feature.py`、`vinn_eval.py` 与 `vinn_select_k.py` 实现 VINN 评测流水线；`train_latent_model.py` 训练 `Latent_Model_Transformer` 作为 VQ 先验。

### 项目流程

```mermaid
flowchart LR
    Data["HDF5 示教集 (可经 compress_data.py 压缩)"] --> Loader["utils.load_data() 按 task_name 与 sample_weights 采样"]
    Loader --> Branch{"imitate_episodes.py (--policy_class)"}
    Branch -->|"ACT"| ACT["ACTPolicy (DETR CVAE / VQ)"]
    Branch -->|"Diffusion"| Diff["DiffusionPolicy (ResNet18 + ConditionalUnet1D + DDIM)"]
    Branch -->|"CNNMLP"| MLP["CNNMLPPolicy (单步 MSE 回归)"]
    ACT --> Ckpt["policy_best.ckpt + dataset_stats.pkl"]
    Diff --> Ckpt
    MLP --> Ckpt
    Ckpt --> Eval["eval_bc() (sim_env.py 仿真或真机 + 可选 ActuatorNetwork)"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant CLI as "imitate_episodes.py (main)"
    participant Data as "utils.load_data & constants"
    participant Pol as "policy.py (ACTPolicy / DiffusionPolicy)"
    participant Sim as "sim_env.py (dm_control MuJoCo)"

    CLI->>Data: "读取 SIM_TASK_CONFIGS / TASK_CONFIGS 与 HDF5 数据集"
    CLI->>Pol: "make_policy(policy_class, policy_config)"
    alt "训练模式 (not --eval)"
        loop "num_steps"
            CLI->>Pol: "policy(qpos, image, actions, is_pad)"
            Pol-->>CLI: "返回 loss_dict (L1+KL 或噪声 MSE) 并反向更新"
        end
        CLI->>Pol: "保存 policy_best.ckpt 与 dataset_stats.pkl"
    else "评测模式 (--eval)"
        CLI->>Pol: "policy.deserialize(ckpt)"
        CLI->>Sim: "make_sim_env(task_name) & env.reset()"
        loop "max_timesteps (DT=0.02)"
            CLI->>Pol: "policy(qpos, curr_image) 生成动作块"
            Pol-->>CLI: "a_hat / naction (可选 temporal_agg 与 ActuatorNetwork)"
            CLI->>Sim: "env.step(target_qpos) 获取下一帧图像与 qpos"
        end
    end
```

> 图依据：基于 `imitate_episodes.py`、`policy.py`、`sim_env.py` 及 `constants.py` 的实际函数调用与模型构建逻辑整理。

## 工程实践

- 依赖栈除 PyTorch 与 `dm_control`/MuJoCo 外，还显式依赖 `robomimic` 的 `r2d2` 分支（用于 `DiffusionPolicy` 的 `ConditionalUnet1D` 与 `SpatialSoftmax`）以及 `diffusers`；需先在本地克隆并 `pip install -e` 仓库内的 `detr` 与外部 `robomimic`。
- `constants.py` 中 `DATA_DIR` 默认硬编码作者环境路径（`/home/zfu/...` 或 `/scr/tonyzhao/datasets`），真机任务配置来自未全部在根目录展开的 `aloha_scripts.constants.TASK_CONFIGS`，复现前须按本地数据集路径与 `camera_names` 调整。
- 使用多相机大容量 HDF5 时建议先用 `compress_data.py` 转为 JPEG 压缩存储，并注意开启 `--use_vq` 时需配合 `train_latent_model.py` 训练对应的 `Latent_Model_Transformer` 先验。

## 局限

本页面是在固定提交 `26bab0789d05` 下的静态源码核对结果，未安装 `robomimic`/`dm_control` 运行训练、仿真评测或移动底盘真机实验；真机共训练完整效果依赖外部私有/托管演示数据集以及 Mobile ALOHA 硬件遥操作环境。

## 关联页面

- [imitation-learning](../methods/imitation-learning.md)
- [robotic-manipulation-systems](../methods/robotic-manipulation-systems.md)

## 参考来源

- [上游 GitHub](https://github.com/MarkFzp/act-plus-plus)
- [核对的 README](https://github.com/MarkFzp/act-plus-plus/blob/26bab0789d05b7496bacef04f5c6b2541a4403b5/README.md)
- [imitate_episodes.py 源码](https://github.com/MarkFzp/act-plus-plus/blob/26bab0789d05b7496bacef04f5c6b2541a4403b5/imitate_episodes.py)
- [policy.py 源码](https://github.com/MarkFzp/act-plus-plus/blob/26bab0789d05b7496bacef04f5c6b2541a4403b5/policy.py)
- [sim_env.py 源码](https://github.com/MarkFzp/act-plus-plus/blob/26bab0789d05b7496bacef04f5c6b2541a4403b5/sim_env.py)
- [档案与版本信息](../../sources/repos/repo-markfzp-act-plus-plus.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
