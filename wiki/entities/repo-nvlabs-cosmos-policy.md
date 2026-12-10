---
type: entity
status: complete
project_id: repo-nvlabs-cosmos-policy
updated: '2026-12-10'
tags:
- repo
- github
summary: NVlabs/cosmos-policy 将 Cosmos-Predict2-2B 视频扩散模型微调为一体化视觉运动策略与规划器，统一生成动作块、未来状态潜变量与状态价值，覆盖 LIBERO、RoboCasa 与 ALOHA 平台。
code: https://github.com/NVlabs/cosmos-policy
repository_owner: NVlabs
original:
- ../../sources/repos/repo-nvlabs-cosmos-policy.md
sources:
- ../../sources/repos/repo-nvlabs-cosmos-policy.md
related:
- ../methods/vla.md
- ../methods/robot-policy-learning.md
---

# cosmos-policy 仓库详情 | NVlabs/cosmos-policy

## 一句话定义

`NVlabs/cosmos-policy` 是论文 *Cosmos Policy: Fine-Tuning Video Models for Visuomotor Control and Planning*（`arXiv:2601.16163`）的官方代码仓库，基于 `Cosmos-Predict2-2B` 视频生成模型微调出兼具动作生成、未来世界预测与价值评估能力的统一视觉运动策略。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| VLA | Vision-Language-Action | 视觉-语言-动作策略范式，本仓库以预训练视频扩散模型替代常见 VLM 作为基座 |
| T5 | Text-to-Text Transfer Transformer | 语言编码器，本仓库推理与训练直接读取预计算的 `.pkl` 任务指令嵌入缓存 |
| DDP / FSDP | Distributed Data Parallel / Fully Sharded Data Parallel | 分布式训练框架，`train.py` 依赖 `torchrun` 多机多卡微调 2B 视频模型 |
| Best-of-N | Best-of-N Planning | 采样 N 组候选动作与未来状态，借助模型自身预测的 $V(s')$ 选择最优动作块 |

## 为什么重要

不同于直接修改视觉语言模型自回归输出离散动作，`cosmos-policy` 把机器人本体状态、多视角图像、动作块（Action Chunk）、未来状态及价值函数全部编码为视频模型的潜帧序列（`state_t=9` 用于 LIBERO、`state_t=11` 用于 RoboCasa/ALOHA）。无需另搭独立策略头，即可在同一模型中完成少步扩散动作去噪、自回归未来图像/本体预测与模型规划。

## 核心机制与资料入口

- **统一潜帧序列化与三合一预测（`cosmos_utils.py`）**：根据 `model.config.state_t` 与 `min_num_conditional_frames` 划分潜帧索引，例如 LIBERO 为 `[blank, curr_proprio, curr_wrist, curr_3rd, action, future_proprio, future_wrist, future_3rd, value]`，ALOHA/RoboCasa 扩展至双腕部或双第三视角帧。推理时分别对动作段（如 `num_denoising_steps_action=5` 或 `10`）、未来状态段与价值段去噪。
- **训练主入口（`cosmos_policy/scripts/train.py`）**：继承 `ImaginaireTrainer` 实现 `CosmosPolicyTrainer`（修正恢复训练时的 `sampler.set_epoch`），配合 `cosmos_policy/config/config.py` 与 `cosmos_policy_experiment_configs.py` 通过 `torchrun` 在 LIBERO、RoboCasa 与 ALOHA 数据集上微调。
- **仿真评测与真机规划服务**：`LIBERO.md` 与 `ROBOCASA.md` 分别调用 `run_libero_eval.py` 与 `run_robocasa_eval.py`；真机 ALOHA 采用客户端-服务端分离架构，由 `cosmos_policy/experiments/robot/aloha/deploy.py` 启动 `PolicyServer`（FastAPI + Uvicorn 监听 `/act`），支持 `use_parallel_inference` 跨多卡并行采样与 Best-of-N 规划（`get_value_prediction` + 集成聚合）。

### 项目流程

```mermaid
flowchart LR
    Pre["预训练基座 (Cosmos-Predict2-2B) + 数据统计 JSON + T5 嵌入缓存"] --> Train["torchrun -m cosmos_policy.scripts.train"]
    Train --> Ckpt["微调策略与规划检查点 (LIBERO / RoboCasa / ALOHA)"]
    Ckpt --> SimEval["run_libero_eval.py / run_robocasa_eval.py"]
    Ckpt --> Server["aloha/deploy.py (PolicyServer /act)"]
    Server --> Plan["Best-of-N 并行采样 + 未来状态预测 + V(s') 选优"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant Client as "run_libero_eval.py / ALOHA Client"
    participant Server as "PolicyServer (aloha/deploy.py)"
    participant Utils as "cosmos_utils.py"
    participant Model as "Cosmos-Predict2 Model (或 WorkerPool)"

    Client->>Utils: "初始化 init_t5_text_embeddings_cache 与 load_dataset_stats"
    Client->>Server: "发送观测图像、qpos 与 task_description (POST /act)"
    Server->>Utils: "get_action() 将本体与多视角图像打包并归一化"
    alt "启用 Best-of-N 规划 (num_queries_best_of_n > 1)"
        Server->>Model: "跨 GPU WorkerPool 并行采样多组动作块与 future_state"
        Model-->>Server: "返回候选 actions 与 future_state_samples_list"
        Server->>Utils: "get_value_prediction() 预测 V(s') 并聚合选最大种子"
    else "基础策略推理"
        Utils->>Model: "单次动作扩散去噪 (num_denoising_steps_action)"
        Model-->>Utils: "输出归一化动作块"
    end
    Utils-->>Client: "反归一化动作块 actions (chunk_size 步)"
```

> 图依据：基于 `cosmos_policy/experiments/robot/libero/run_libero_eval.py`、`cosmos_policy/experiments/robot/aloha/deploy.py` 及 `cosmos_policy/experiments/robot/cosmos_utils.py` 的调用逻辑整理。

## 工程实践

- 环境安装强烈依赖 `SETUP.md` 提供的 Docker + `uv` 工作流：根 `pyproject.toml` 将 `libero`、`robocasa`、`aloha` 设为 `conflicts` 互斥依赖组，需按任务单独执行 `uv sync --extra cu128 --group <target> --python 3.10`（其中 `cosmos_policy/pyproject.toml` 另锁有不同子依赖版本，需按文档命令统一由根目录 `uv` 驱动）。
- 启动评测或训练前必须正确传入与模型匹配的 `--dataset_stats_path`（JSON）和 `--t5_text_embeddings_path`（`.pkl` 缓存），否则无法在线编码任务文本或还原真实动作尺度。
- 文档明确提示训练入口必须使用 `cosmos_policy/scripts/train.py`，不要误用基础视频模型目录下残留的同名训练脚本；且官方建议测试所用 GPU 型号与训练环境保持一致以防数值精度变化影响扩散采样表现。

## 局限

本页面是在固定提交 `18a2accadf4e` 下的静态代码与文档核对结果，未在本地 GPU/Docker 环境中执行 `uv sync`、下载 Hugging Face 2B 权重或复现 LIBERO/RoboCasa/ALOHA 仿真与真机成功率。

## 关联页面

- [vla](../methods/vla.md)
- [robot-policy-learning](../methods/robot-policy-learning.md)

## 参考来源

- [上游 GitHub](https://github.com/NVlabs/cosmos-policy)
- [核对的 README](https://github.com/NVlabs/cosmos-policy/blob/18a2accadf4e7a3531e56754102af5a24d2316da/README.md)
- [LIBERO.md 评测与训练文档](https://github.com/NVlabs/cosmos-policy/blob/18a2accadf4e7a3531e56754102af5a24d2316da/LIBERO.md)
- [run_libero_eval.py 源码](https://github.com/NVlabs/cosmos-policy/blob/18a2accadf4e7a3531e56754102af5a24d2316da/cosmos_policy/experiments/robot/libero/run_libero_eval.py)
- [aloha/deploy.py 源码](https://github.com/NVlabs/cosmos-policy/blob/18a2accadf4e7a3531e56754102af5a24d2316da/cosmos_policy/experiments/robot/aloha/deploy.py)
- [档案与版本信息](../../sources/repos/repo-nvlabs-cosmos-policy.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
