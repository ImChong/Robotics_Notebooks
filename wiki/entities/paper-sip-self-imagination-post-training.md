---
type: entity
tags: [paper, world-model, wam, manipulation]
status: complete
updated: 2026-12-07
project_id: sip-self-imagination-post-training
arxiv: "2612.06153"
project: https://bofangjia.github.io/SIP/
code: https://github.com/BofangJia/SIP
related:
  - ../methods/generative-world-models.md
  - ../methods/vla.md
sources:
  - ../../sources/papers/sip-arxiv-2612-06153.md
  - ../../sources/sites/sip-self-imagination-post-training.md
  - ../../sources/repos/sip-self-imagination-post-training.md
original:
  - ../../sources/papers/sip-arxiv-2612-06153.md
summary: "SIP 只用成功闭环轨迹中真正被动作专家采纳的想象未来后训练世界模型，保留原生流匹配与冻结的动作解码路径。"
---

# SIP：将想象对齐到行动，用自想象后训练世界动作模型 | Aligning Imagination to Action: Self-Imagination Post-Training for World Action Models

## 一句话定义

SIP 将成功执行前曾经想象、并用于解码动作的未来作为后训练目标，不用执行后的实拍作为目标，只更新未来生成的适配器。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| SIP | Self-Imagination Post-Training | 用自己的成功想象进行后训练 |
| WAM | World Action Model | 世界动作模型 |
| IDM | Inverse Dynamics Model | 从期望或想象未来解码控制动作 |
| LoRA | Low-Rank Adaptation | 只接在未来生成路径的低秩适配 |

## 为什么重要

预测出来的画面像真视频，不代表给定动作专家会把它变成成功动作。SIP 用实际是否完成任务区分可执行的想象与单纯逼真的预测。

## 核心机制

1. 当前策略每次以观测、机器人状态和指令为条件采样未来；冻结的表征路径和逆动力学专家解码出动作块，执行前缀后再规划。每个完整 rollout 只有一个二元成功标签。
2. 选成功回合中动作解码前的想象未来，用原生流匹配更新世界模型 LoRA；动作专家与表征路径保持冻结，表征路径使用禁用适配器的骨干。录到的后继观测只进入后续条件，不当监督靶。
3. 任务均衡的成功监督避免成功样本多的任务主宰训练；每轮由上一轮策略重新采集，非把历史成功轨迹全部拼接。训练后推理依然要先想象再解码。

```mermaid
flowchart LR
    A["观测、机器人状态、任务指令"] --> B["当前 WAM 采样想象未来"]
    B --> C["冻结表征与动作专家解码动作块"]
    C --> D["执行前缀，闭环滚动"]
    D --> A
    D --> E{"完整回合是否成功"}
    E -->|是| F["用执行前的想象未来做流匹配"]
    E -->|否| G["不用于成功监督"]
    F --> H["更新未来生成 LoRA"]
    H --> B
```

## 评测与对比

- 表 1：FastWAM-IDM 在 LIBERO-Plus 全部 10,030 变体的总成功率从 76.08% 到 80.15%；SIP 只在 LIBERO 做后训练，且不是每一扰动类别都改善。
- 表 2：RoboTwin 2.0 的 clean/randomized 均值，FlowWAM 91.79% → 93.51%、Long-WAM 94.31% → 94.85%；仅 InternW0 用 clean 采集，故不能把所有 randomized 数字都叫零样本。
- 表 3：FastWAM-IDM 同一轮同一批 rollout，回归实拍后继观测 68.49%，拟合成功想象 77.32%；12 轮只更新世界模型是 80.15%，不是与前两个数字同一训练轮数。
- 表 8：双臂 AgileX PiPER 四项任务、每任务每条件 20 次，Long-WAM 标准条件 63.75% → 85.00%，动态彩色灯光 40.00% → 77.50%；不是对任意任务或机器人的统一成功率。

## 工程实践

公开 MIT 仓库含七类基座适配与仿真采集、训练、评估入口，需另备基础模型权重、模拟器等依赖；本文做静态代码核对，未运行模型或设备。按源码 README，LIBERO-Plus 的论文默认预算为 Spatial/Object/Goal/Long 220/280/300/520 控制步，扩展配置另计，统一预算后才比较成绩。

### 源码运行时序图

核对 `sip/__main__.py`、`sip/method/loop.py`、`data.py` 与 `train.py`。

```mermaid
sequenceDiagram
    participant U as "python -m sip loop"
    participant L as "method/loop.py"
    participant R as "envs/rollout.py"
    participant D as "method/data.py"
    participant T as "method/train.py"
    U->>L: "读取本轮配置和上轮适配器"
    L->>R: "launch：采集闭环 episodes"
    R-->>L: "状态条件、想象未来及回合标签"
    L->>D: "pack 打包回合数据"
    L->>T: "启动训练进程并传入 pack"
    T->>D: "采样训练决策记录"
    T->>T: "world_loss，更新生成适配器"
    T-->>L: "写入下一轮检查点"
```

## 局限与风险

- 要有可靠回合成功判定并获得足够成功样本；标签不给每个动作块细粒度信用，成功回合里的局部想象也不等同于真实状态。
- 方法针对显式有想象路径的 IDM 型 WAM，不能直接套到部署时跳过未来生成的纯动作路径；也未证明新任务上不需要实地验证。

## 结论

适配已固定的动作专家时，成功闭环中实际使用的想象能提供与真实执行相关的监督；训练目标应与部署接口对齐。

## 关联页面

- [生成式世界模型](../methods/generative-world-models.md)：从生成保真度转到以决策结果验收。
- [视觉语言动作模型](../methods/vla.md)：区分直接输出动作与先预测后解码。

## 参考来源

- [论文归档](../../sources/papers/sip-arxiv-2612-06153.md)
- [项目页归档](../../sources/sites/sip-self-imagination-post-training.md)
- [官方源码归档](../../sources/repos/sip-self-imagination-post-training.md)

## 推荐继续阅读

- [Fast-WAM](./paper-fast-wam.md)：区分其显式想象的 IDM 变体与部署直出动作的默认设置。
