---
type: entity
status: complete
project_id: repo-allenzren-open-pi-zero
updated: '2026-12-10'
tags:
- repo
- github
summary: allenzren/open-pi-zero 的仓库级技术档案；基于 PaliGemma 与动作专家的 Pi0 VLA 模型开源复现，提供 Hydra 驱动的训练流水线与 SimplerEnv 仿真评测入口。
code: https://github.com/allenzren/open-pi-zero
repository_owner: allenzren
original:
- ../../sources/repos/repo-allenzren-open-pi-zero.md
sources:
- ../../sources/repos/repo-allenzren-open-pi-zero.md
related:
- ../methods/vla.md
- ../methods/robot-policy-learning.md
---

# open-pi-zero 仓库详情 | allenzren/open-pi-zero

## 一句话定义

`allenzren/open-pi-zero` 是 Physical Intelligence $\pi_0$ 视觉-语言-动作（VLA）模型的第三方 PyTorch 开源复现，结合预训练 3B PaliGemma VLM 与动作专家，利用 Flow Matching 生成机器人动作块并在 SimplerEnv 中完成闭环评测。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| VLA | Vision-Language-Action | 视觉-语言-动作模型，融合图像、指令与本体感觉直接输出控制动作 |
| VLM | Vision-Language Model | 视觉语言大模型，本仓库采用 `paligemma-3b-pt-224` 作为多模态骨干 |
| MoT | Mixture-of-Transformers | 多专家共享注意力交互但各自保留独立权重的架构（用于 VLM 与动作专家耦合） |
| DDP | DistributedDataParallel | PyTorch 分布式数据并行训练机制，配合 `torchrun` 用于单机/多机多卡训练 |

## 为什么重要

官方 $\pi_0$ 早期论文并未同步开放完整训练代码，`open-pi-zero` 提供了结构清晰、支持端到端训练与 SimplerEnv 评测的开源基线实现。其复现了分块因果掩码（VLM 块自关注、本体状态块关注自身与 VLM、动作块关注全部）以及 Beta/Uniform 时间步采样的 Flow Matching 目标，并公开了 Bridge 与 Fractal 数据集的预训练检查点与推理耗时/显存基准，便于研究者快速开展 VLA 微调与对比实验。

## 核心机制与资料入口

从 `src/model/vla/pizero.py`、`src/agent/train.py` 与 `src/agent/eval.py` 可见系统核心结构：
1. **双专家混合骨干（`PiZero` / `PiZeroInference`）**：由 `vision_tower` + `multi_modal_projector`（源自 PaliGemma）、`embed_tokens` 词嵌入以及 `joint_model` 组成；动作与时间步经 `ActionEncoder` 与 `SinusoidalPosEmb` 编码，支持 `action_expert_adaptive_mode`（adaLN）或标准 $\pi_0$ 拼接模式。
2. **数据与配置管理**：统一由 `scripts/run.py` 作为 Hydra 入口加载 `config/train/*.yaml` 或 `config/eval/*.yaml`，实例化配置中 `_target_` 指定的 `TrainAgent` 或 `EvalAgent`；训练数据由 `TorchRLDSInterleavedDataset` 读取 OXE/RLDS 格式数据集，并将动作与本体状态归一化至 `[-1, 1]`。
3. **训练与评测代理**：`TrainAgent` 支持 `torch.compile`、bfloat16、`bitsandbytes` 8-bit 优化器及可选 LoRA/量化；`EvalAgent` 当前专门对接作者分支的 `simpler_env`（含本体状态输入支持），通过 1 步 PaliGemma 前向（缓存 KV Cache）与 10 步动作专家 Flow Matching 积分输出动作块（如 `horizon_steps=4`，按任务频率执行前 2 步或全部 4 步）。

### 项目流程

```mermaid
flowchart LR
    Cfg["Hydra 配置 (config/train|eval/*.yaml)"] --> Run["入口 scripts/run.py"]
    Run -->|训练模式| Train["TrainAgent (src/agent/train.py)"]
    Run -->|评测模式| Eval["EvalAgent (src/agent/eval.py)"]
    Data["OXE / RLDS 数据集"] --> Train
    Train --> Model["PiZero 模型 (PaliGemma + Action Expert)"]
    Model -->|Flow Matching 损失| Ckpt["模型检查点 (.pt)"]
    Ckpt --> Eval
    Sim["SimplerEnv 仿真环境"] <-->|观测与动作块| Eval
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant CLI as "启动脚本 (scripts/run.py)"
    participant Agent as "评测代理 (EvalAgent / eval.py)"
    participant Env as "仿真环境 (simpler_env + env_adapter)"
    participant Model as "推理模型 (PiZeroInference / pizero.py)"

    CLI->>Agent: "解析 Hydra 配置并调用 agent.run()"
    Agent->>Model: "加载 checkpoint_path 权重并可选 torch.compile"
    Agent->>Env: "env.reset() 获取初始图像、本体状态与语言指令"
    loop "每个回合步 (直到完成或超时)"
        Agent->>Env: "env_adapter 预处理图像与本体状态"
        Agent->>Model: "前向计算 PaliGemma KV Cache + 10 步 Flow Matching 动作块"
        Model-->>Agent: "返回 horizon_steps 维动作序列"
        Agent->>Env: "连续执行前 act_steps 步动作并记录视频"
    end
```

图依据：基于提交 `c3df7fb` 下的 `scripts/run.py`、`src/agent/eval.py`、`src/agent/train.py` 与 `src/model/vla/pizero.py` 整理。

## 工程实践

- **环境与依赖锁死**：`pyproject.toml` 锁定 `python==3.10.*`、`torch==2.5.0`、`transformers==4.47.1`、`tensorflow==2.15.0`、`numpy==1.26.4` 与 `bitsandbytes==0.45.0`，推荐使用 `uv sync` 安装；若需 SimplerEnv 评测，须并行克隆作者提供的 `allenzren/SimplerEnv` 分支并以可编辑模式安装。
- **训练资源与加速配置**：按 `README.md` 与 `slurm/train_multi_gpu.sh` 记录，训练设置 `lr=5e-5`、全局 batch size 1024；单机 8 卡配合 `bfloat16`、`torch.compile(mode="default")` 与 8-bit 优化器可将每卡 batch 16 峰值显存压在约 40GB；训练/评测前需 `source scripts/set_path.sh` 设定 `VLA_DATA_DIR`、`VLA_LOG_DIR` 与 `TRANSFORMERS_CACHE`（存放 `paligemma-3b-pt-224`）。
- **控制频率适配**：作者在 README 中指出 Bridge 数据为 5Hz、Fractal 为 3Hz，在 4 步动作块设置下 Bridge 策略执行全部 4 步效果更好，而 Fractal 策略仅执行前 2 步（`act_steps=2`）更稳健。

## 局限

- 本页是对固定提交 `c3df7fb062175c16f69d7ca4ce042958ea238fb7` 的静态源码与文档核对，未下载 PaliGemma 权重、OXE 数据集，也未运行任何训练或 SimplerEnv 仿真复现。
- 当前复现采用单视角图像（256 tokens、无历史帧）与长度 4 的动作块，与原版 $\pi_0$ 论文附录中的三视角相机及 50 步动作块存在设定差异；`EvalAgent` 源码注释亦明确当前仅支持 SimplerEnv。
- 代码以 MIT 许可发布，但依赖的 PaliGemma 基础权重与 RLDS 数据集受各自上游协议约束。

## 关联页面

- [vla](../methods/vla.md)
- [robot-policy-learning](../methods/robot-policy-learning.md)

## 参考来源

- [上游 GitHub](https://github.com/allenzren/open-pi-zero)
- [核对的 README](https://github.com/allenzren/open-pi-zero/blob/c3df7fb062175c16f69d7ca4ce042958ea238fb7/README.md)
- [实验入口 scripts/run.py](https://github.com/allenzren/open-pi-zero/blob/c3df7fb062175c16f69d7ca4ce042958ea238fb7/scripts/run.py)
- [核心模型定义 src/model/vla/pizero.py](https://github.com/allenzren/open-pi-zero/blob/c3df7fb062175c16f69d7ca4ce042958ea238fb7/src/model/vla/pizero.py)
- [档案与版本信息](../../sources/repos/repo-allenzren-open-pi-zero.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
