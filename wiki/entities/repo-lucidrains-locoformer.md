---
type: entity
status: complete
project_id: repo-lucidrains-locoformer
updated: '2026-12-10'
tags:
- repo
- github
summary: lucidrains/locoformer 的独立仓库级详情；面向跨本体长上下文自适应的 Transformer-XL 腿足通用运动策略 PyTorch 实现。
code: https://github.com/lucidrains/locoformer
repository_owner: lucidrains
original:
- ../../sources/repos/repo-lucidrains-locoformer.md
sources:
- ../../sources/repos/repo-lucidrains-locoformer.md
related:
- ../methods/robot-policy-learning.md
- ../methods/policy-optimization.md
---

# locoformer 仓库详情 | lucidrains/locoformer

## 一句话定义

`lucidrains/locoformer` 是基于 PyTorch 实现跨本体长上下文自适应运动控制（CoRL 2025《LocoFormer》）的开源库，利用 Transformer-XL 跨试验记忆缓存与多形态状态/动作读写接口，在强域随机化中学习上下文在线适应能力。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| Transformer-XL | Transformer Extra Long | 带段级递归记忆缓存的因果自注意力骨干，跨多个 episode 保持上下文 |
| PPO | Proximal Policy Optimization | 近端策略优化算法，脚本默认用于更新 Actor/Critic 参数 |
| GAE | Generalized Advantage Estimation | 广义优势估计，由 `Locoformer` 内部调用计算策略梯度优势 |
| CPG | Central Pattern Generator | 中枢模式发生器，`train_microduck.py` 可选用于辅助双足摆动腿相位 |

## 为什么重要

跨本体通用腿足控制面临两个核心痛点：不同机器人状态与动作维度的异构性，以及真机遭遇物理扰动（负载变化、关节增益衰减、地形打滑）后的在线适应需求。`lucidrains/locoformer` 提供了一个模块化且可直接安装（`pip install locoformer`）的 PyTorch 实现：一方面通过异构编码/解码选择器统一处理多种形态，另一方面通过跨试验（cross-trial）拼接记忆缓存与世界模型潜空间预测，使策略无需显式系统辨识即可在上下文窗口内完成自适应；同时提供了从 MuJoCo Microduck 双足到 Gymnasium 的即跑示例。

## 核心机制与资料入口

仓库结构分为核心包 `locoformer/` 与顶层实验脚本 `train_*.py`：

- **异构嵌入与读写（`locoformer/locoformer.py`、`discrete-continuous-embed-readout`）**：`Locoformer` 通过 `StateEmbedder` 接收不同维度的本体状态列表（`dim_state`）并按 `state_id` 映射至统一隐空间，输出侧经 `unembedder` 的 `selectors` 切分对应关节通道并使用连续 Beta/高斯或离散分布采样动作（`unembedder.sample`）。
- **长上下文 Transformer-XL 与动态表征**：`TransformerXL` 结合 `rotary-embedding-torch`、`hyper-connections` 与可选 `gru_layers` / `MemoryMLP` 维护最多 `max_mem_segments` 段的历史键值缓存，使上下文横跨多次连续试验；同时支持 `ForwardDynamics` 潜在状态预测损失、HL-Gauss 分布式价值估计（`hl-gauss-pytorch`）与可选的 SPO/状态熵正则。
- **双足与多环境实验脚本**：`train_microduck.py` 实现 `MicroduckEnv`（自动克隆 `pollen-robotics/microduck_rl` 的 MuJoCo MJCF 场景 `scene_walk.xml`），以 50 Hz 控制频率训练双足行走；`train_microduck_supermimic.py` 结合 `locoformer/supermimic.py` 与 `supermimic-pytorch` 在 `MicroDuckEnvs` 中加入质量/刚度/摩擦域随机化与多试验上下文；`train_animal.py` 与 `train_gym.py` 则演示了多任务联合训练框架。

### 项目流程

```mermaid
flowchart LR
    Env["异构环境观测<br/>MicroduckEnv (MuJoCo) / Gym"] --> Emb["StateEmbedder<br/>按 state_id 映射不同维度状态"]
    Emb --> TXL["TransformerXL + 跨试验记忆缓存<br/>结合历史动作与隐状态推理"]
    TXL --> Readout["Unembedder (selector_index)<br/>输出动作分布并采样"]
    Readout --> Replay["memmap-replay-buffer<br/>存储多试验轨迹与上下文段"]
    Replay --> Update["PPO / HL-Gauss / 状态预测联合更新<br/>Adam + GAE"]
```

## 源码运行时序图

以下以 README 推荐的 `uv run train_microduck.py` 为主线，结合 `locoformer/locoformer.py` 展示前向采样与训练交互时序：

```mermaid
sequenceDiagram
    autonumber
    participant CLI as "uv run train_microduck.py"
    participant Assets as "ensure_microduck_assets()"
    participant Env as "MicroduckEnv (MuJoCo)"
    participant Model as "Locoformer (locoformer.py)"
    participant TrainerOpt as "Adam (base / actor / critic)"

    CLI->>Assets: "检查或 git clone pollen-robotics/microduck_rl 获取 scene_walk.xml"
    CLI->>Env: "实例化 MicroduckEnv(mjcf_path, control_hz=50)"
    CLI->>Model: "实例化 Locoformer(embedder, unembedder, transformer)"
    loop 采样与 PPO 训练周期
        Env-->>CLI: "observe() 返回 37D 状态与地形/接触状态"
        CLI->>Model: "locoformer(state, cache=..., state_id=0, selector_index=0)"
        Model-->>CLI: "返回 action_logits 与更新后的 XL cache"
        CLI->>Model: "unembedder.sample(action_logits)"
        CLI->>Env: "执行 step(action) 并累积奖励与轨迹片段"
        CLI->>TrainerOpt: "计算 GAE / PPO / 辅助损失并更新三组优化器"
    end
```

图依据：`README.md`、`train_microduck.py`（`ensure_microduck_assets`、`MicroduckEnv`）与 `locoformer/locoformer.py`。

## 工程实践

- **高版本 PyTorch 与实验脚本依赖**：`pyproject.toml` 要求 `python >= 3.10` 与 `torch >= 2.8`，且多份 `train_*.py` 采用 PEP 723 内联依赖头（`# /// script`），推荐使用 `uv run train_microduck.py` 自动隔离解析运行依赖。
- **外部资产自动拉取**：运行 `train_microduck.py` 或 `train_microduck_supermimic.py` 时若本地不存在 `microduck_rl` 目录，脚本会自动通过 `git clone --depth 1` 拉取 `pollen-robotics/microduck_rl`；离线环境下需提前把该仓放在当前或上级目录。
- **WIP 演进定位**：README 标题明确标注 `(wip)`，仓内除原论文核心的 Transformer-XL 跨本体策略外，还密集融合了作者近期复现的多项新实验（如 `SuperMimic` 世界模型、HL-Gauss 价值头与 SPO 等），复用时需区分哪些超参属于论文主线，哪些属于新增实验组件。

## 局限

- 本页基于提交 `837537a` 的静态源码与配置文件核对，未执行 `pytest` 单元测试或启动 MuJoCo 训练验证 2M 步双足涌现效果。
- 仓库以 MIT 协议开源，但作者标注仍处 WIP 状态且深度依赖大量自研外部 PyPI 包（`assoc-scan`、`discrete-continuous-embed-readout`、`supermimic-pytorch` 等），长期生产锁定需固定完整依赖树版本。

## 关联页面

- [robot-policy-learning](../methods/robot-policy-learning.md)
- [policy-optimization](../methods/policy-optimization.md)

## 参考来源

- [上游 GitHub](https://github.com/lucidrains/locoformer)
- [核对的 README](https://github.com/lucidrains/locoformer/blob/837537a30a4bb9d846448eda77a742fe5894c372/README.md)
- [pyproject.toml](https://github.com/lucidrains/locoformer/blob/837537a30a4bb9d846448eda77a742fe5894c372/pyproject.toml)
- [locoformer/locoformer.py](https://github.com/lucidrains/locoformer/blob/837537a30a4bb9d846448eda77a742fe5894c372/locoformer/locoformer.py)
- [train_microduck.py](https://github.com/lucidrains/locoformer/blob/837537a30a4bb9d846448eda77a742fe5894c372/train_microduck.py)
- [档案与版本信息](../../sources/repos/repo-lucidrains-locoformer.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
