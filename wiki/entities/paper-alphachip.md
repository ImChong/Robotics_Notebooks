---
type: entity
project_id: alphachip
arxiv: "2004.10746"
doi: "10.1038/s41586-021-03544-w"
venue: "Nature 2021; 2024 Addendum"
project: https://deepmind.google/blog/how-alphachip-transformed-computer-chip-design/
code: https://github.com/google-research/circuit_training
tags: [paper, google, stanford, reinforcement-learning, eda, chip-design]
status: complete
updated: 2026-12-25
summary: "AlphaChip 以 Edge-GNN 和 PPO 从 netlist 逐个布局 macros，用快速代理指标训练并由 EDA 核查真实 QoR；2024 发布20 TPU blocks 预训练权重，三代 TPU 作者报告平均线长3.2/4.5/6.2%缩短。"
related:
  - ../methods/reinforcement-learning.md
  - ../methods/policy-optimization.md
  - ../methods/coding-agent-verification-loops.md
  - ./article-openai-chip-design-rtl.md
  - ./openai-jalapeno.md
original:
  - ../../sources/blogs/deepmind_alphachip_20240926.md
  - ../../sources/papers/alphachip_graph_placement_nature_2021.md
sources:
  - ../../sources/blogs/deepmind_alphachip_20240926.md
  - ../../sources/papers/alphachip_graph_placement_nature_2021.md
  - ../../sources/papers/alphachip_nature_addendum_2024.md
  - ../../sources/repos/google-circuit-training.md
---

# AlphaChip：从强化学习到生产芯片宏布局

## 一句话定义

AlphaChip 把芯片宏单元的物理布局转成离散强化学习：根据网表结构、一部分已放置 macros 和合法位置 mask，逐个安排宏单元，通过近似布线成本提高布局质量，再由真实 EDA 流程核验。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| EDA | Electronic Design Automation | 芯片设计自动化 |
| PPA | Power, Performance, Area | 功耗、性能、面积 |
| RL | Reinforcement Learning | 强化学习 |
| PPO | Proximal Policy Optimization | 策略优化算法 |
| GNN | Graph Neural Network | 网表图表征 |
| QoR | Quality of Results | 实际物理设计结果质量 |

## 为什么重要

物理设计是受约束的组合优化。用经验跨多个 block 学习可转移布局策略，类似机器人 RL 以快速仿真训练、以真实执行验收；它不是用语言模型生成整颗芯片。

## 核心原理

| 项 | 内容 |
|---|---|
| 机构 | 谷歌（Google Research / DeepMind 与 CI2）；斯坦福大学（Stanford） |
| 论文 | 2020预印、Nature2021（2024补记命名 AlphaChip） |
| 输入 | 已综合/聚类网表、几何、连接、目标画布与物理约束 |
| 输出 | macro 位置；单元由 FD/DREAMPlace 等布置，签核需独立 EDA |
| 实现 | TensorFlow / TF-Agents + Reverb，多 worker PPO |
| 开源 | Apache-2.0 官方仓及20 TPU blocks 预训练 checkpoint，非完整生产栈 |

动作是现有 macro 在合法网格中的位置；观测包含网表图节点/边、当前 macro、动态布局和 mask。Edge-GNN 形成特征，策略按序放置，未完成普通步的 proxy cost 归零；末端由解析 placer 摆放标准单元，使用线长、拥塞、密度 proxy。论文训练用负加权和，最终真实 PPA/QoR 由商业 EDA 在共同设置下验证，不等于 proxy 值本身。

```mermaid
flowchart LR
  RTL["已综合网表 / 技术约束"] --> Cluster["标准单元聚类 / 网格"]
  Cluster --> State["部分布局与合法位置 mask"]
  State --> GNN["Edge-GNN 与 actor"]
  GNN --> Place["选择 macro 网格位置"]
  Place --> State
  Place --> Fill["宏放置终止后 FD / DREAMPlace"]
  Fill --> Proxy["近似线长 / 拥塞 / 密度"]
  Proxy --> Learn["PPO 更新策略"]
  Learn --> GNN
  Fill --> EDA["冻结 macro / EDA 标准单元与签核"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant Train as learning.train_ppo
  participant Buffer as ppo_reverb_server
  participant Collect as ppo_collect
  participant Env as CircuitEnv
  participant PLC as PlacementCost / placer
  participant Eval as learning.eval
  Train->>Train: 构造网表特征 / actor value / 可选载入权重
  Train->>Buffer: 发布 policy variables
  loop 每次采集及学习
    Buffer-->>Collect: policy / model id
    Collect->>Env: reset / 逐 macro action
    Env->>PLC: place_node / translate index
    Env->>PLC: 终止后 FD 或 DREAMPlace
    PLC-->>Env: 代理线长拥塞密度
    Env-->>Collect: terminal reward
    Collect->>Buffer: 写入 episode
    Buffer-->>Train: 轨迹
    Train->>Train: PPO learner 更新
    Train->>Buffer: 清 replay / 更新 variables
  end
  Eval->>Env: 评测并保存 placement
```

实际入口和 .plc 输出按官方 Ariane 与多 netlist pretrain 文档，未执行训练；仓内成本包装器的默认权重1/1/0.5 与 Nature 主文1/0.01/0.01 不同，配置可能覆盖。不可将源码默认值与生产实验直接混用。

## 实验与评测

Nature Table1 五个 TPU block：同一 clustered netlist 与商用 EDA 流程，RL 并非所有指标都优于人工：Block2 面积830470→694757 µm²、功耗3.56→3.13W，而 TNS 98.1→170ns；Block3 TNS 0.2→2.2ns。原文单块微调16GPU、每worker 10CPU/32环境，不能等同单卡数小时或完整芯片 tapeout；商业 QoR 计算本身可达72h。公开 checkpoint 是20 TPU blocks 的预训练起点。

2024博客官方两图：

| TPU | AlphaChip 放置模块数 | 相对人工平均线长减少 |
|---|---:|---:|
| v5e | 10 | 3.2% |
| v5p | 15 | 4.5% |
| Trillium | 25 | 6.2% |

这是作者实际部署报告的 block 数与布局线长，不是总芯片数、整体 PPA 统一提升或推理加速倍率；也报告应用于 Axion、MediaTek 扩展。

## 与其他工作对比

[OpenAI 模型 RTL 优化](./article-openai-chip-design-rtl.md) 在更前段改逻辑、流水线和代码并验证等价性；AlphaChip 针对已经综合的 netlist 的物理布局。[Jalapeño](./openai-jalapeno.md) 是芯片运行时的推理效率与硬件/编译器/软件联合设计证据，三者指标不能相乘。

## 结论

- 训练代理指标和签核指标要分别保存；借鉴 RL 不等于取消商业 EDA。
- 域内预训练和计算规模影响结果；默认开放代码不等同原生产训练、商用数据和签核均公开。
- 用户复现优先开放 Ariane benchmark，不必追求生产 TPU 数据。

## 工程实践

官方 GitHub Apache-2.0，Linux、TensorFlow + TF-Agents/Reverb；Ariane 四过程示例 ppo_reverb_server、train_ppo、ppo_collect、eval。需要 placement_cost 二进制、DREAMPlace/依赖、netlist/initial.plc，预训练权重可用于后续微调。实际生产 EDA/网表另授权。

## 局限与风险

2024 Addendum 的 Nature PDF 直连失败，仅核验出版方预览和原稿可见部分，未声称其第二页全文通读；用户指定2024博客及2020预印/2021论文已读（正式版从同 DOI 的剑桥课件镜像补足）。原文的初始布局处理、域内预训练与先进工艺节点影响复制；不能将相对内部基线的表现泛化到任意公开 benchmark。源码静态核对，未实跑。

## 关联页面

- [强化学习](../methods/reinforcement-learning.md)
- [策略优化](../methods/policy-optimization.md)
- [Coding Agent 验证闭环](../methods/coding-agent-verification-loops.md)
- [OpenAI RTL 设计与评测](./article-openai-chip-design-rtl.md)
- [执行器驱动链选型闭环](../queries/actuator-drive-chain-selection-loop.md)：查阅板级布局和驱动板的验收方法。
- [Jalapeño 推理芯片](./openai-jalapeno.md)

## 参考来源

- [2024 原博客及图表](../../sources/blogs/deepmind_alphachip_20240926.md)
- [正式论文与预印](../../sources/papers/alphachip_graph_placement_nature_2021.md)
- [2024 Addendum 可见部分与2022更正](../../sources/papers/alphachip_nature_addendum_2024.md)
- [官方实现](../../sources/repos/google-circuit-training.md)

## 推荐继续阅读

- [Google DeepMind 原博客](https://deepmind.google/blog/how-alphachip-transformed-computer-chip-design/)
- [Nature 2021](https://doi.org/10.1038/s41586-021-03544-w)
- [AlphaChip 实现](https://github.com/google-research/circuit_training)
