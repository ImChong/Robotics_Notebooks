---
type: entity
project_id: zdtaichu-5-1-4b
repository_owner: Taichu-AI
tags: [repo, robot-use-agent, multimodal, embodied-ai, reinforcement-learning]
status: complete
updated: 2026-12-22
project: https://taichu-ai.github.io/ZDTaichu5.1-4B/
code: https://github.com/Taichu-AI/ZDTaichu5.1-4B
weights: https://huggingface.co/TaichuAI/ZDTaichu5.1-4B
original:
  - ../../sources/sites/zdtaichu-5-1-4b.md
  - ../../sources/repos/zdtaichu-5-1-4b.md
  - ../../sources/models/zdtaichu-5-1-4b.md
sources:
  - ../../sources/sites/zdtaichu-5-1-4b.md
  - ../../sources/repos/zdtaichu-5-1-4b.md
  - ../../sources/models/zdtaichu-5-1-4b.md
  - ../../sources/datasets/zdtaichu-5-1-rua-sft.md
  - ../../sources/datasets/zdtaichu-5-1-rua-rl.md
related:
  - ../methods/robot-agent-harness.md
  - ../methods/embodied-agent-benchmarking.md
  - ./paper-pyrua-coder.md
  - ./dataset-zdtaichu-5-1-rua-sft.md
  - ./dataset-zdtaichu-5-1-rua-rl.md
summary: "ZDTaichu 团队的物理世界理解和长程机器人使用智能体：语言模型生成 Python 工具调用，PyRUA 执行 VLA 技能或末端控制并返回观测；公开通用权重、后训练代码、两类数据和仿真评测入口。"
---

# ZDTaichu5.1-4B：物理世界理解与长程机器人操作

**英文：** ZDTaichu5.1-4B: A Multimodal Foundation Model for Physical World Understanding and Long-Horizon Embodied Action

## 一句话定义

用同一多模态因果语言模型输出推理、任务计划及 Python 机器人控制程序，通过 PyRUA 执行器做闭环操作。它是 **RUA 高层决策模型**，并不直接以固定频率生成电机角度。

## 英文缩写速查

| 缩写 | 英文全称 | 用途 |
|---|---|---|
| RUA | Robot-Use Agent | 会调用机器人接口并根据执行反馈调整的智能体 |
| EEF | End Effector | 末端执行器 |
| VLA | Vision-Language-Action | 视觉语言条件下的动作模型 |
| SFT | Supervised Fine-Tuning | 对已标注的有效模型回合做监督学习 |
| RL | Reinforcement Learning | 通过执行反馈优化策略 |
| GAE | Generalized Advantage Estimation | 估计各次请求的训练优势 |

## 核心信息

- **发布方：** ZDTaichu Team（Taichu-AI / TaichuAI），2026 年 12 月发布；官方引用为技术博客，未另确认 arXiv 论文。
- **模型结构：** Qwen3.5-4B 语言解码器（混合注意力）、C-RADIOv4-H 动态分辨率视觉编码器、Pixel Shuffle 压缩及 MLP 投影、多模态位置编码 M-RoPE；模型配置位置上限 262144 token，不表示常规操作必用这么长的上下文。
- **交付：** [HF 模型](https://huggingface.co/TaichuAI/ZDTaichu5.1-4B)、[ModelScope 镜像](https://modelscope.cn/models/TaichuAI/ZDTaichu5.1-4B)，另有 [SFT 数据](./dataset-zdtaichu-5-1-rua-sft.md) 与 [在线 RL 起点清单](./dataset-zdtaichu-5-1-rua-rl.md)。

## 为什么重要

把语言决策与技能/运动执行分开，模型可以在不换权重的情况下改任务指令和调用不同执行原语。训练数据也不是传统固定频率动作轨迹，而是有观测、推理、代码、执行反馈的多轮交互。

## 核心原理

1. 多图及视频经视觉编码、压缩与跨模态投影，和文字、工具上下文拼入自回归解码器。
2. 语言模型按子目标生成代码，可调用已有 VLA 技能，也可通过末端姿态/位移与夹爪工具直接控制；执行器和仿真负责实际运动。
3. 反馈用来核查子目标、纠正抓取与插入误差、重新规划；执行失败不能只看模型说成功。
4. 作者技术文章描述故障回合中挖掘经仿真验证的恢复段与子目标示范，并做跨环境 SFT 和异步在线 RL。**公开 RL 快照**仅有分别启动 LIBERO/RoboTwin 的训练入口，README 明确当前清理后已移除混合环境训练，奖励政策也改版且未在 GPU 完成复验；不把发布代码的每个参数倒推为原成绩条件。

```mermaid
flowchart LR
  I["任务指令、图像/视频、反馈历史"] --> E["视觉编码与语言解码"]
  E --> C["生成计划和 Python 工具调用"]
  C --> H["PyRUA Harness"]
  H --> V["VLA 技能"]
  H --> D["直接末端控制"]
  V --> S["仿真/机器人"]
  D --> S
  S --> F["观测与执行结果"]
  F --> I
```

## 评测与对比

| 作者报告的仿真协议 | LIBERO-PRO | RoboTwin 2.0 | RoboCasa365 | RoboDojo 完成度 / 成功率 |
|---|---:|---:|---:|---:|
| 通用权重，调用 VLA | 85.00% | 64.00% | 46.80% | 未列 |
| 通用权重，Direct EEF | 83.10% | 41.60% | 14.80% | 25.28 / 17.62% |
| 未公开的 RoboDojo 专项权重 | — | — | — | 38.77 / 34.17% |

直接 EEF 模式中 LIBERO-PRO 比该表 Astra 的 82.00% 高 1.10 个百分点，但 RoboTwin 与 RoboCasa 的 Astra 仍为 66.40% / 36.40%。不能推广成整体超过 Astra。五项空间具身问答平均 64.57 分，14 项通用/空间问答平均 71.06 分；问答分数不是机器人执行成功率。三段双臂实机展示包含吸管/试管与七片拼图，没有可核对的真机重复试验分母、硬件对照或实时延迟表。

## 工程实践

### 代码运行时序

```mermaid
sequenceDiagram
  participant R as run_eval.py
  participant M as 固定任务清单
  participant P as pyrualean play
  participant A as 模型 API
  participant S as 仿真环境
  R->>M: 读取任务和 seed
  R->>P: 为每个 episode 启动子进程
  loop 停止条件或预算之前
    P->>A: 指令、历史和观测
    A-->>P: Python 工具调用
    P->>S: 执行技能或末端控制
    S-->>P: 观测与任务状态
  end
  P-->>R: result.json
  R->>R: summary.json 区分有效结果与全清单分母
```

- 官方提供三个环境共 700 个固定起点（200/250/250），另有 RoboDojo seed 2 的独立 210/2100 清单；不把发布清单直接乘宣传成功率来虚构成功次数。RoboDojo 另需固定版 Isaac Sim/Isaac Lab、cuRobo、SAM3 和 DA3；不只是一个模型。
- `--plan` 不运行仿真；`--smoke` 最多四场、每场 300 秒和八个模型回合，适合先核对 SDK。验收记录须含模型版本、VLA 开关、任务 seed、结果 JSON、缺失/基础设施失败、全清单与有效结果两种成功率。
- SFT 支持数据验证及 dry-run，RL 需要已运行的 Ray 集群、匹配的 vLLM/Megatron 和仿真资源，不能只装 verl 就开训。公开模型仓的 HF API 记录 BF16 safetensors 5,652,353,536 个参数值，文件合计 11,304,890,108 字节（约 10.53 GiB）；“4B”是发布命名，**不是整套权重只需 8GB**。RTX 3070 8GB 无法完整 BF16 常驻，量化或卸载还需实际验证。

## 局限

官方 `harness/Real/` 目前只有占位文件，尚未公开实机完整部署脚本；RoboDojo 专项权重未发布。GitHub 源码 Apache-2.0，不代表全部模型和数据都按该许可证：权重需遵守 Qwen 与 NVIDIA C-RADIO 上游许可，两套数据均 CC BY-NC 4.0 并有第三方条件。本次核对源码和数据文档，不宣称运行完整 GPU 训练或独立实机复现。

## 关联页面

- [机器人智能体执行框架](../methods/robot-agent-harness.md) 与 [具身智能体评测](../methods/embodied-agent-benchmarking.md)：执行契约和评测分母。
- [PyRUA-Coder](./paper-pyrua-coder.md)：共享执行框架的上游机制。
- [RUA-SFT](./dataset-zdtaichu-5-1-rua-sft.md)、[RUA-RL](./dataset-zdtaichu-5-1-rua-rl.md)：多轮监督与在线环境起点是两类产物。

## 参考来源

- [官方技术博客](../../sources/sites/zdtaichu-5-1-4b.md)
- [训练和执行源码归档](../../sources/repos/zdtaichu-5-1-4b.md)
- [模型卡及权重元数据](../../sources/models/zdtaichu-5-1-4b.md)

## 推荐继续阅读

先看同一个任务的 With VLA 和 Direct EEF 差别，再看脚本怎样归档每轮反馈与失败分类；最后比较 SFT 的回合级 loss 和 RL 的请求级 advantage。
