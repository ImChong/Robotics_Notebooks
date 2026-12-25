---
type: entity
project_id: nvidia-isaac-gr00t-dreams-blueprint
project: https://developer.nvidia.com/blog/enhance-robot-learning-with-synthetic-trajectory-data-generated-by-world-foundation-models/
tags: [synthetic-data, world-model, gr00t, nvidia, hmi-papers, manipulation]
status: complete
updated: 2026-12-25
venue: "NVIDIA Technical Blog · 2025"
summary: "NVIDIA Isaac GR00T-Dreams 蓝图将目标本体的少量遥操作、Cosmos 视频生成、质量过滤与 IDM 动作标注串成训练数据流程；与 DreamGen 研究论文区分。"
original:
  - ../../sources/blogs/nvidia-gr00t-dreams-blueprint.md
  - ../../sources/repos/nvidia-gr00t-dreams.md
sources:
  - ../../sources/sites/gr00t-sim-dataset-card.md
  - ../../sources/blogs/nvidia-gr00t-dreams-blueprint.md
  - ../../sources/repos/nvidia-gr00t-dreams.md
  - ../../sources/papers/hmi_p068_gr00t-dreams-synthetic-trajectories.md
  - ../../sources/repos/humanoid-motion-intelligence.md
related:
  - ./gr00t-mimic-blueprint.md
  - ./paper-gr00t-n1-6.md
  - ./paper-hrl-stack-34-gr00t-n1.md
  - ./paper-notebook-dreamgen-unlocking-generalization-in-robot-learn.md
  - ./paper-hrl-stack-35-dreamdojo.md
  - ../concepts/world-action-models.md
  - ./humanoid-motion-intelligence.md
  - ../methods/vla.md
  - ../methods/generative-data-augmentation.md
  - ../methods/video-generation-workflow.md
---

# NVIDIA Isaac GR00T-Dreams Blueprint · 面向人形机器人学习的合成轨迹蓝图

## 一句话定义

GR00T-Dreams 是 NVIDIA 的参考工作流（HMI P068），把目标机器人生成视频转成带伪动作标签的训练数据，不是策略模型，也不是 [DreamGen 论文节点](./paper-notebook-dreamgen-unlocking-generalization-in-robot-learn.md)的重复版本。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| WFM | World Foundation Model | 这里负责预测后续视频的世界基础模型 |
| IDM | Inverse Dynamics Model | 从间隔观测估计动作块 |
| VLA | Vision-Language-Action | 消费视频、指令及动作数据的策略 |
| IF / PA | Instruction Following / Physics Alignment | DreamGenBench 视频指标，不等同于机器人任务完成率 |

## 为什么重要

同一台机器人只做少量遥操作，就能让视频模型更贴近目标本体，再用新的指令扩大数据覆盖。最难的不是合成更多画面，而是保证画面、动作标签和实际控制接口对得上。

## 核心机制

1. **适配目标本体。** 用少量同本体遥操作数据后训练 Cosmos Predict-2。生成时给初始图像和新指令，不是用文字直接产生关节命令。
2. **生成并筛选。** 蓝图以 Cosmos Reason 检查合成视频是否符合任务及可用性预期。视觉筛选不能证明关节、力及接触轨迹可执行。
3. **标动作再训练。** IDM 由相隔视频帧估计中间动作，按目标本体数据协议写标签，再以这些样本训练策略，可与真数据共同训练。真实样本、伪标签和策略执行结果应分开记录。

```mermaid
flowchart LR
  R["目标本体遥操作"] --> P["后训练 Cosmos Predict-2"]
  I["初始图像与新指令"] --> G["生成候选视频"]
  P --> G
  G --> F["检查指令完成和视频质量"]
  F --> D["IDM 从视频估计动作块"]
  D --> V["伪动作视频数据训练策略"]
  R --> V
  V --> H["另行验证真机任务"]
```

**与早期 N1 和 Mimic 的区别：** N1 白皮书使用 WAN2.1-I2V-14B 生成神经轨迹与 DexMimicGen 生成仿真轨迹；[Mimic 蓝图](./gr00t-mimic-blueprint.md)利用 Omniverse/Cosmos Transfer-1 扩展已有技能的仿真与视觉变化；Dreams 蓝图用 Cosmos Predict-2 扩展新行为和场景，再补 IDM 动作标签。N1.6 公开卡确认使用真实与蓝图合成数据，却未给出完整版本专属混合比例，不能把 36 小时复述为 N1.6 训练时间。参见 [公开数据与官方博客归档](../../sources/sites/gr00t-sim-dataset-card.md)。

## 工程实践

- [生成式数据增强](../methods/generative-data-augmentation.md)：保存原始帧、提示词、筛选分数、模型版本和动作 schema；区分原始轨迹与多次生成的派生样本。
- [VLA](../methods/vla.md)：在混合训练前检查相机视角、帧率、时间戳、动作维度及归一化。例如公开 GR-1 脚本用 `gr1_arms_waist` 微调，不应拿去直接作为 Unitree G1 接口。
- [视频生成与编辑](../methods/video-generation-workflow.md)：先检查输入格式。公开转换器的 `--cosmos_predict2` 按 93 帧、16 FPS 建时间戳，并以零填充初始化动作；不经 IDM 写标签的中间数据不能当作动作真值。
- 固定提交的 `dump_idm_actions.py` 静态核查发现：并发预取按 `as_completed` 收集，再按顺序写步号。并发完成顺序不保证等于帧顺序。复现时先测帧与标签映射；本次未执行 GPU 路径，未测其发生率或影响。

## 源码运行时序图

对应公开仓 [`NVIDIA/GR00T-Dreams`](https://github.com/NVIDIA/GR00T-Dreams)（`ec3881d4`）的 GR-1 路径（`IDM_dump/dump_idm_actions.py`），不是 NVIDIA 内部 N1.5 配置；上游环境与权重需另行加载。

```mermaid
sequenceDiagram
  participant C as Cosmos Predict-2
  participant P as GR-1 预处理脚本
  participant L as LeRobot 格式数据
  participant I as dump_idm_actions
  participant N as GR00T N1 微调
  C->>P: 输出带指令文件名的 MP4
  P->>P: 指令与视频编号配对，按本体裁切
  P->>L: 转换为元数据、视频与占位动作 Parquet
  L->>I: 提供视频帧、时间戳和本体配置
  I->>I: IDM 批处理与反归一化，同时间步动作聚合
  I->>L: 写伪动作 Parquet 并保留配套元数据
  L->>N: 供 gr1_arms_waist 数据配置读取
```

## 实验与评测读法

- **真机示范：** NVIDIA 技术文章展示 Fourier GR-1 开笔记本、放橘子和敲击，以及 Franka、SO-100 的示例；不是一套在任意本体上复用的同权重策略成绩。
- **视频基准：** 公开实现给出 Qwen/GPT-4o 指令跟随与物理对齐评估入口。视频评分衡量生成质量，不替代策略闭环成功。DreamGen 的研究统计归属原论文。
- **时间：** 官方文章以 36 小时描述为 N1.5 生成合成训练数据的流程，并估计人工采集近三个月。这不是完整 N1.5 训练用时，也不是同条件吞吐基准。

## 结论

可从已有目标本体的数据扩大行为覆盖，但应先验证伪标签是否与视频和本体协议相符，再验证能否改善真实任务。不要用视频评分或生成时间代替闭环验证。

## 局限与风险

- 相同前后图像可能对应多套关节和接触历史；遮挡、接触滑移和生成失真都会污染 IDM 标签。
- [官方仓](https://github.com/NVIDIA/GR00T-Dreams)公开参考实现，主仓 Apache-2.0。不表示生产版 N1.5 配方、数据和外部权重也按同一许可全部开放。
- 本次只验证目录转换、指令提取两个 CPU 入口；未运行 Cosmos、IDM 或策略微调，没有真机复验。

## 与其他工作对比

| 项目 | 解决的问题 | 边界 |
|---|---|---|
| GR00T-Dreams 蓝图 | 把视频生成、动作标注和下游训练串联 | 不是单一策略 |
| [DreamGen](./paper-notebook-dreamgen-unlocking-generalization-in-robot-learn.md) | 研究神经轨迹的行为与环境泛化 | 研究论文、公开实现和视频基准单列 |
| [GR00T N1](./paper-hrl-stack-34-gr00t-n1.md) | 从视觉与指令预测动作 | 是数据消费端；与 N1.5 不混作同一结果 |
| [DreamDojo](./paper-hrl-stack-35-dreamdojo.md) | 动作条件下预测未来视觉状态 | 用途偏推演与评测，不是此蓝图的动作标注入口 |

## 关联页面

- [HMI 论文覆盖导读](../queries/hmi-papers-coverage.md)
- [Humanoid Motion Intelligence](./humanoid-motion-intelligence.md)
- [世界动作模型](../concepts/world-action-models.md)

## 参考来源

- [NVIDIA 蓝图技术原文与核查记录](../../sources/blogs/nvidia-gr00t-dreams-blueprint.md)
- [官方共享实现、固定版本与入口核查](../../sources/repos/nvidia-gr00t-dreams.md)
- [HMI P068 策展来源](../../sources/papers/hmi_p068_gr00t-dreams-synthetic-trajectories.md)

## 推荐继续阅读

读 [DreamGen 论文详情](./paper-notebook-dreamgen-unlocking-generalization-in-robot-learn.md)核对各研究实验，再按[官方源码归档](../../sources/repos/nvidia-gr00t-dreams.md)沿本体配置和数据入口核验。
