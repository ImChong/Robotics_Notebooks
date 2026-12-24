---
type: entity
project_id: datum
arxiv: "2612.35146"
project: https://bennidict23.github.io/Datum-4B/
code: https://github.com/bennidict23/Datum-4B
weights: https://huggingface.co/benni23/Datum-4B-SFT
dataset: https://huggingface.co/datasets/benni23/Datum-LIBERO
status: complete
updated: 2026-12-23
tags: [paper, robotics, robot-use-agent, sft, hku, ntu]
summary: "用仿真特权状态生成带推理文字及动作 JSON 的脚本示范，低成本监督微调 4B 原生 RUA，再用在线 GRPO 巩固技能。"
original:
  - ../../sources/papers/datum-arxiv-2612-35146.md
sources:
  - ../../sources/papers/datum-arxiv-2612-35146.md
  - ../../sources/repos/datum.md
  - ../../sources/sites/datum-project.md
related:
  - ../concepts/robot-use-agent.md
  - ../methods/imitation-learning.md
  - ../methods/reinforcement-learning.md
  - ../tasks/manipulation.md
  - ./paper-pear-robot-use-rl.md
  - ./paper-async-rua.md
---

# Datum：仿真脚本示范训练原生 RUA / A Simple yet Surprisingly Strong Baseline for Native Robot-Use Agents

[论文](https://arxiv.org/abs/2612.35146) · [项目页](https://bennidict23.github.io/Datum-4B/) · [代码](https://github.com/bennidict23/Datum-4B) · [SFT 权重](https://huggingface.co/benni23/Datum-4B-SFT) · [RL 权重](https://huggingface.co/benni23/Datum-4B-RL) · [数据](https://huggingface.co/datasets/benni23/Datum-LIBERO)

## 一句话定义

用仿真特权状态和任务脚本生成推理及 JSON 动作监督，不依赖真人示范或更强教师模型即可微调原生机器人使用智能体。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| RUA | Robot-Use Agent | 原生生成机器人使用指令 |
| SFT | Supervised Fine-Tuning | 监督微调 |
| GRPO | Group Relative Policy Optimization | 在线组相对策略优化 |
| LoRA | Low-Rank Adaptation | 低秩适配 |

## 为什么重要

Qwen3.5-4B 在冷启动 RL 仅完成 1952 次尝试中的 4 次；二值终局奖励很难教会全新技能。脚本可先提供细粒度监督，后续 RL 提升熟悉技能的可靠性。

## 核心信息

| 项目 | 内容 |
|---|---|
| 机构 | 香港大学（The University of Hong Kong）、南洋理工大学（Nanyang Technological University）、北京大学（Peking University）、新加坡科技研究局（A*STAR）、中山大学（Sun Yat-sen University） |
| 作者 | Chubin Zhang、Zhibin Wang、He Zhu、Xingrui Yu、Yikai Zhao、Yuhan Chen、Bo An、Lingkai Kong |
| 版本 | arXiv:2612.35146v1（2026-12-21） |
| 代码 | Apache-2.0 |
| 基座 | Qwen3.5-4B |

## 核心原理

仿真脚本读取物体姿态与接触，决定抓放、开关抽屉、关门、旋钮及推动等六种技能；配对真值 reasoning 模板与动作 JSON。输入是指令、控制规则、当前外部/腕部图像及实测末端位姿和夹爪宽度，无历史帧、无特权物体坐标。动作 arm 中 x/y/z（cm）、roll/pitch/yaw（rad）以及 gripper width（+1 打开、−1 闭合、0 不变）；表示随控制说明变化，不是关节控制目标列表。

示范增强：固定实际运动，同时改变坐标原点、轴朝向、角度单位、字段名、绝对/相对表示，随之变换观测、提示与标签；扰动后只保留能够由脚本完成任务的恢复标签，而非错误动作。2,543 训练布局排除近似评测布局。69,177 个独特机器人样本抽出 98,832 条训练记录（70%）；其余 42,357 条是模型对通用问答的回放（30%），LoRA 同时调整视觉与语言，监督 reasoning 和动作。SFT 后合并适配器，40 次 GRPO 更新，成功二值奖励。

### 流程总览

```mermaid
flowchart LR
    A["仿真真值：物体姿态、接触"] --> B["脚本技能与恢复验证"]
    B --> C["表达变换、推理与动作 JSON"]
    D["通用问答回放"] --> E["Qwen3.5-4B SFT"]
    C --> E
    E --> F["在线 GRPO 巩固"]
    G["运行时：RGB、实测状态、提示"] --> H["SFT 或 RL 模型"]
    E --> H
    F --> H
    H --> I["解析并执行末端命令"]
    I --> G
```

## 源码运行时序图

```mermaid
sequenceDiagram
    participant CLI as datum CLI
    participant Env as datum.generation
    participant Data as JSONL data
    participant SFT as datum.sft
    participant Q as datum.qwen
    participant Lib as datum.libero
    CLI->>Env: generate
    Env-->>Data: verified observations and labels
    CLI->>SFT: sft
    Data->>SFT: robot and replay records
    SFT->>Q: encode and train answer loss
    Q-->>SFT: merged checkpoint
    CLI->>Lib: libero evaluation
    Lib->>Q: current observation
    Q-->>Lib: generated text
    Lib->>Lib: parse action and step controller
    Lib-->>CLI: episode outcome and logs
```

真实机器人 replay 是记录动作的离线转换预览；不是实际控制验证。RL 使用 PEAR 训练配置/补丁，见[源码归档](../../sources/repos/datum.md)。

## 评测与指标

| 模型 | LIBERO 2000次 | LIBERO-Plus 784次 | LIBERO-Pro 448次 | H100等效GPU小时 |
|---|---:|---:|---:|---:|
| PEAR-27B | 74.4% | 60.3% | 61.8% | 约33000 |
| Datum SFT | 74.3% | 63.6% | 63.4% | 37.5 |
| Datum SFT+RL | 80.6% | 73.2% | 68.3% | 130.1 |

## 训练成本、消融与真机对比

1/880 是按理论 BF16 吞吐换算再对 PEAR 的 LIBERO 更新成本估算，非同机壁钟；另外约 415 CPU 核小时生成示范。主 RL 采样标准评测起点，不能称未见布局；另用 800 留出起点，20 次更新 595→642 成功。删除旋钮示范时，专门转旋钮任务 0/20→0/20，完整示范组 8→16/20。单臂仿真 Franka 到不同真实机械臂免重训，但有固定标定及动作接口适配，抓放 15/20 两组均相同；无颜色提示匹配 2/10→4/10。真实实验不代表复杂多阶段控制。

## 工程实践

可先运行离线样例检查动作单位、基坐标系与夹爪符号；再验证仿真闭环和真实观察。论文的夹爪反号对照 SFT 94/100，而 ±5 阈值规则仅 0/100；给操作示例后 91/100。应独立验收 SDK 的规则理解、命令执行及成功回执。公开代码有 generate、sft、libero 和真实 replay/predict；未加载权重或执行训练。作者公开 runner 使用单回合 Transformers，而论文并行 vLLM，结果可能不同。

## 局限与风险

额外任务仍需要脚本或其他示范；二值奖励仅凭单一留出技能对照尚不能证明所有技能均无法学习。真机只验证单臂抓放及颜色匹配。论文附录 C 在 32 并行环境的 BF16 峰值为 20.7 GiB，不能当作单环境推理预算，更不能据此保证 RTX3070 8GB 能直接跑。
 
数据卡：训练池 69,177 独特样本，实际发布 68,705 个决策（472 未采样）；98,832 JSONL 行保留变换后表达和重复，公开数据仅机器人部分。模型卡声明包含 MMLU-Pro 测试集回放，不应用该集作为独立留出评测。

## 结论

**先用可验证模拟器脚本解决动作监督冷启动，再用在线 RL 巩固，比单纯等待稀疏成功奖励更具工程可控性。** 成本及泛化结论受数据、布局和训练协议限制。

## 关联页面

- [机器人使用智能体](../concepts/robot-use-agent.md)
- [模仿学习](../methods/imitation-learning.md)
- [强化学习](../methods/reinforcement-learning.md)
- [机器人操作](../tasks/manipulation.md)
- [PEAR](./paper-pear-robot-use-rl.md)
- [AsyncRUA](./paper-async-rua.md)
- [Agentic Robotics](../../roadmap/depth-agentic-robotics.md)

## 参考来源

- [论文通读归档](../../sources/papers/datum-arxiv-2612-35146.md)
- [项目页归档](../../sources/sites/datum-project.md)
- [源码、模型、数据归档](../../sources/repos/datum.md)

## 推荐继续阅读

- [附录 C–F](https://arxiv.org/html/2612.35146v1) — 成本换算、真实评测、规则变化、未见技能对照。
