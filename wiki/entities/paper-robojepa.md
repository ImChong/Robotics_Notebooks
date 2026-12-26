---
type: entity
project_id: robojepa
arxiv: "2610.10515"
project: https://robojepa.github.io/
code: https://github.com/facebookresearch/robo_jepa
tags: ["meta", "mila", "jepa", "world-models", "mpc"]
status: complete
updated: 2026-12-25
summary: "RoboJEPA 在固定 V-JEPA 2.1 编码器上训练 22M–8B 动作条件预测器，研究 latent 多步预测误差与训练 FLOPs 以及图像目标闭环规划的关系。"
original:
  - ../../sources/papers/robojepa_arxiv_2610_10515.md
sources:
  - ../../sources/papers/robojepa_arxiv_2610_10515.md
  - ../../sources/repos/robojepa.md
  - ../../sources/sites/robojepa.md
related:
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../concepts/world-action-models.md
  - ./paper-vjepa2.md
---
# RoboJEPA（多本体动作条件潜世界模型的规模律）

## 一句话定义

RoboJEPA 在固定 V-JEPA 2.1 编码器上训练 22M–8B 动作条件预测器，研究 latent 多步预测误差与训练 FLOPs 以及图像目标闭环规划的关系。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| JEPA | Joint Embedding Predictive Architecture | 在潜空间预测观测表征 |
| CEM | Cross-Entropy Method | 候选采样与精英分布更新 |
| MPC | Model Predictive Control | 滚动预测优化与再观测 |

## 核心信息

| 项 | 内容 |
|---|---|
| 作者 | Artem Zholus、Nicolas Beltran-Velez、Jianhao Yuan、Sarath Chandar、Tushar Nagarajan、Daniel Severo、Koustuv Sinha、Michal Drozdzal、Adriana Romero Soriano、Jeannette Bohg、Nicolas Ballas、Mahmoud Assran |
| 机构 | 元宇宙人工智能（Meta AI）FAIR、Chandar Research Lab、蒙特利尔学习算法研究所（Mila）、蒙特利尔理工学院 |
| 论文版本 | v1 · 2026-10-07 |
| 代码 | [官方仓库](https://github.com/facebookresearch/robo_jepa) |
| 许可 | CC BY-NC-SA 4.0 源码及模型，数据和编码器许可需分别核对 |

## 为什么重要

RoboJEPA 在固定 V-JEPA 2.1 编码器上训练 22M–8B 动作条件预测器，研究 latent 多步预测误差与训练 FLOPs 以及图像目标闭环规划的关系。 这一设计应与直接输出实时关节控制或生成未来像素的模型区分，部署时需核对真实输入输出、评测条件与系统时延。

## 核心原理

固定 V-JEPA 2.1 ViT-G/384（每 patch 1664D；240×320 图像为15×20 patch）；预测器接收历史视觉 patch、动作、本体状态、视角及 embodiment id，帧因果 attention 输出下一时刻 latent。4D RoPE 加入 view，RMSNorm/QK normalization 与 GQA。训练混合 teacher-forcing L1 与 K-step AR L1，预训练 K=2、cooldown K=10；23 个公开数据集、12 本体、26 动作空间、2,871,300 片段，15,022 video hours 与 6,692 action hours，不能相加或都当真人遥操。规划输入 goal image 编码出的 latent；CEM 对候选控制滚动预测后最小化终点每 token L1，闭环返回一部分动作并再观察，视觉解码器仅用于展示。

### 流程总览

```mermaid
flowchart LR
  n0["历史多视图与动作状态"] --> n1["冻结 V-JEPA 2.1 encoder"]
  n1["冻结 V-JEPA 2.1 encoder"] --> n2["动作条件 predictor 与缓存"]
  n2["动作条件 predictor 与缓存"] --> n3["候选 rollout 的目标 latent L1"]
  n3["候选 rollout 的目标 latent L1"] --> n4["CEM 最佳动作前缀"]
  n4["CEM 最佳动作前缀"] --> n5["实机或 RoboCasa 再观测"]
```

## 规模律与规划评测对比

| 实验 | 结果 |
|---|---|
| 规模律 | L(C)=E+A C^(α−γ ln C)，在 22M–2B 拟合，4B/8B 验证；DROID/RoboCasa 外推误差 0.6/1.4×10⁻³，标准幂律 2.0/3.7×10⁻³ |
| 模拟任务 | 论文报告总计超过 50k 在线评测；难非贪心物体交互在 >10²² FLOPs、2B/4B/8B 才明显可解 |
| 真机 8B 30 trials/task | Grasp 67%、Object Lift 50%、Pick and Place 27% |
| 真机 4B | 60%、30%、21%（作者报告表 3/12） |

真机 DROID/Franka 使用左外部相机和腕相机 240×320，goal cost 仅左视角，3D TCP 平移 + 1D gripper 搜索，冻结旋转。附录 B 明确世界模型5Hz 的训练步长、控制器10Hz，7D delta 拆成两个等长 substep；但规划计算墙钟仍为数秒。表13：H=5、context=2、执行 prefix=2、cold/warm CEM 15/10、全局4096候选；分布式 GPU 集群规划仍要数秒，非实时。附录 I 单 H200 1B predictor 240p 两视图 B=16：eager 217.1ms → AOT 96.7ms；冷启动 15–20min→1.2–1.5s（不含离线编译40–60min）。

上述实验均为作者报告，未独立复现。

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant P0 as Robot server
  participant P1 as policy_client.py
  participant P2 as WorldModel.encode_images
  participant P3 as mpc_utils.cem
  participant P4 as WorldModel.rollout / step
  P0->>P1: 请求 / 输入
  P1->>P2: 编码或检索
  P2->>P3: 批量推演或执行
  P3->>P4: 返回候选或验证
  P4-->>P0: 返回结果
```

该图根据公开运行入口与关键实现路径绘制，未实际执行完整 benchmark。

## 工程实践

公开 app.main、app.main_distributed 训练以及 app.robo_jepa.world_model.WorldModel.load_pretrained。scripts/deployment/agents/world_model/policy_client.py 接机器人 server，mpc_utils.cem 采样7D（平移3/旋转3/夹爪1），translation_only/use_gripper 控制实际搜索维度；WorldModel.rollout/step 使用缓存，跨 rank 汇总候选并选精英。README 列 22M–8B 多步 checkpoint 与 720p 三视图微调权重直链，需单独 frozen encoder 权重。未下载大权重或启动真机。

## 局限与风险

规模律在特定数据、固定编码器、任务和训练区间拟合，不是任意世界模型性能保证。图像目标和文本目标的 π0.5/π0-FAST 对照不是完全相同输入；8B 拾放 27% 仍不可靠。权重公开但实际部署用集群、多 GPU 候选搜索；8B 不可直接类比为单卡机器人实时策略。完整统一数据转换中仓库 README 目前只列 DROID 和 AgiBot converter，其他需自行获取/适配。

## 结论

RoboJEPA 在固定 V-JEPA 2.1 编码器上训练 22M–8B 动作条件预测器，研究 latent 多步预测误差与训练 FLOPs 以及图像目标闭环规划的关系。

- 8B 指 predictor 规模，不包括固定 encoder；真实耗时取决于候选数和多 GPU。
- 离线 9-step latent L1 是作者观察到的有效代理，而不是替代真机验收的证据。
- 保留独立的图像目标 CEM 路线，与直接生成 action chunk 的 V-JEPA Policy 区分。

## 关联页面

- [基于模型的强化学习（与本文无奖励 CEM 潜空间规划区分）](../methods/model-based-rl.md)
- [generative-world-models](../methods/generative-world-models.md)
- [world-action-models](../concepts/world-action-models.md)
- [vjepa2](./paper-vjepa2.md)

- [对应纵深路线](../../roadmap/depth-wam.md)

## 推荐继续阅读

- [原论文](https://arxiv.org/abs/2610.10515)
- [官方项目页](https://robojepa.github.io/)
- [官方实现](https://github.com/facebookresearch/robo_jepa)

## 参考来源

- [论文归档](../../sources/papers/robojepa_arxiv_2610_10515.md)
- [官方仓库核查](../../sources/repos/robojepa.md)
- [项目页核查](../../sources/sites/robojepa.md)
