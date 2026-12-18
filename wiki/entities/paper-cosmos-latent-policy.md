---
type: entity
project_id: cosmos-latent-policy
arxiv: "2612.23913"
project: https://zyshan0929.github.io/Cosmos-Latent-Policy/
tags: [paper, manipulation]
status: complete
updated: 2026-12-18
original:
  - ../../sources/papers/cosmos-latent-policy-arxiv-2612-23913.md
sources:
  - ../../sources/papers/cosmos-latent-policy-arxiv-2612-23913.md
  - ../../sources/sites/cosmos-latent-policy.md
related:
  - ../methods/generative-world-models.md
  - ../tasks/manipulation.md
summary: "先用冻结的视频生成器训练指令条件查询，再移除生成器，让动作专家从查询和视觉状态生成动作。"
---

# 用视频潜在先验学习动作策略 | Cosmos-Latent-Policy: Video Foundation Model is Action Policy Learner in Latent Space

## 一句话定义

先用冻结的视频生成器训练指令条件查询，再移除生成器，让动作专家从查询和视觉状态生成动作。

## 英文缩写速查

- **VAE**：变分自编码器；把视频预编码为 latent 作为去噪监督。
- **WAM**：世界动作模型；此处是用于对照的未来预测与动作联合路线。

## 为什么重要

视频生成器在第一阶段参与去噪监督；第二阶段和部署不再生成视频。比较速度时，应拆开一次性预训练、后训练和动作块推理。

## 核心机制

第一阶段把 256 个可学习 query（共 1.05M 参数）作为冻结视觉语言推理器与冻结视频生成器间唯一的条件通道；用网页、第一视角和机器人视频的预编码 latent 计算去噪损失。第二阶段去掉生成器和 VAE，保留按层读取的视觉状态和查询状态。视觉 token 在指令之前，因果掩码使其不读语言；查询读取视觉和指令，成为指令到动作专家的路径。动作专家同时接收当前本体状态，以 10 次 Euler 更新生成 16 步动作块。跨 9 种本体、22 个数据集的中训练约 20 万回合。

```mermaid
flowchart LR
    A["视频与描述"] --> B["冻结视频生成器的去噪监督"]
    B --> C["训练 256 个条件 query"]
    C --> D["丢弃视频生成器与 VAE"]
    E["相机与任务指令"] --> F["推理器输出视觉和查询状态"]
    D --> F
    F --> G["动作专家与本体状态"]
    G --> H["生成 16 步动作块"]
```

## 实验与评测

- 仿真：LIBERO 99.1%，RoboTwin 2.0 90.8%。LIBERO-Plus 七类扰动平均是 91.5%，其中机器人初始状态扰动为 **88.1%**；直接用 LIBERO 策略对整个 LIBERO-Plus 零样本评估是 84.1%，不是 91.5%。
- 效率：图 4 在 SimplerEnv 官方步数限制下对比 65.4% 与 64.4%（共享中训练设置）。9B 策略后训练 FLOPs 和等效 GPU 时分别是 16B Cosmos3-Nano 对照的约 1/2.7 和 1/1.9；同 GPU 动作块 240 ms，约为该对照的 1/5，与 Fast-WAM 接近。这不包含全部一次性训练成本，也不是感知到电机的端到端延迟。
- 真机：UR7e 五项任务每项 50 条训练示范、4 个种子各试 10 次，共 200 次。平均 **81.0%（162/200），π0.5 为 54.5%（109/200）**。

## 与其他工作对比

在标准 LIBERO（Table 1）上，Cosmos-Latent-Policy（99.1%）与主流 VLA/WAM（Xiaomi-Robotics-0 98.9%、LingBot-VA 98.5%、World Guidance 98.5%、π0.5 97.1%）持平；在七类扰动的 LIBERO-Plus 上取得 91.5% 平均成功率（初始状态扰动 88.1%），高于 World Guidance（84.8%）、Motus（83.3%）与 Cosmos3-Nano。在效率上，9B 策略相比 16B Cosmos3-Nano 对照在匹配 SimplerEnv 成功率时后训练 FLOPs 与 GPU 时分别减少约 2.7× 与 1.9×，动作块延迟（240 ms）降至约 1/5（接近部署不生成视频的 Fast-WAM）；UR7e 真机五项任务均值为 81.0%，高于 π0.5 的 54.5%。与推理期仍需预测未来视频的 WAM 相比，该工作把视频生成器只留在第一阶段作为潜空间监督。

## 源码运行时序图

不适用。Code 和 Hugging Face 标为 NVIDIA 内部评审，未见官方可运行实现、检查点或该论文完整数据包。上图依据论文，不是对源码调用的复现。

## 工程实践

区分完整预训练开销、图 4 的对齐后训练开销和上线耗时。部署预算还要另计相机采样、传输和已执行动作的步数。

## 局限与风险

只用 clean 数据训练时，RoboTwin 随机化场景表现为 40.6%，低于 Motus 的 49.5% 与 π0.5 的 46.0%；RoboDojo 成功率接近地板，不能以 LIBERO 近饱和表现外推。以上数字为作者报告，本次没有运行评测。

## 结论

先用冻结的视频生成器训练指令条件查询，再移除生成器，让动作专家从查询和视觉状态生成动作。

- 比较是否真的跳过未来视频，而不是把动作块延迟当实际控制频率。
- 将论文展示、开放材料和本地复现分开记录。
- 按原文评测口径比较，不把特定设置的数字泛化到别的机器或任务。

## 关联页面

- [生成式世界模型](../methods/generative-world-models.md)
- [机器人操作](../tasks/manipulation.md)
- [世界动作模型纵深路线](../../roadmap/depth-wam.md)

## 参考来源

- [原文 v1 核对](../../sources/papers/cosmos-latent-policy-arxiv-2612-23913.md)
- [项目页核对](../../sources/sites/cosmos-latent-policy.md)

## 推荐继续阅读

先读 §3 图 2，沿 query 路径看语言如何进入动作专家；再对照图 4 和附录 F.6 的开销口径。
