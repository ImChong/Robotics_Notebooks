---
type: entity
project_id: vjepa-policy
arxiv: "2609.37250"
project: https://breez3young.github.io/vjepa-policy/
code: https://github.com/breez3young/VJEPA-Policy
tags: ["tsinghua", "sjtu", "fudan", "ustc", "teleai", "gamma-robotics", "jepa", "world-action-models"]
status: complete
updated: 2026-12-25
summary: "冻结 V-JEPA 2.1 视觉编码器与 T5，联合学习未来 latent predictor 和流匹配动作专家；DROID 无动作标签的预测器预训练可提高同等下游训练预算下的泛化。"
original:
  - ../../sources/papers/vjepa_policy_arxiv_2609_37250.md
sources:
  - ../../sources/papers/vjepa_policy_arxiv_2609_37250.md
  - ../../sources/repos/vjepa-policy.md
  - ../../sources/sites/vjepa-policy.md
related:
  - ../methods/generative-world-models.md
  - ../methods/vla.md
  - ../concepts/world-action-models.md
  - ./paper-vjepa2.md
---
# V-JEPA Policy（预测视觉潜变量世界动作模型）

## 一句话定义

冻结 V-JEPA 2.1 视觉编码器与 T5，联合学习未来 latent predictor 和流匹配动作专家；DROID 无动作标签的预测器预训练可提高同等下游训练预算下的泛化。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| JEPA | Joint Embedding Predictive Architecture | 在潜空间预测观测表征 |
| WAM | World Action Model | 耦合未来预测与动作生成 |
| MPC | Model Predictive Control | 滚动预测优化与再观测 |

## 核心信息

| 项 | 内容 |
|---|---|
| 作者 | Yang Zhang、Jiangyuan Zhao、Chenyou Fan、Jiayu Hu、Xiu Yuan、Chenjia Bai、Xiu Li |
| 机构 | 清华大学、上海交通大学、复旦大学、中国科学技术大学、圣路易斯华盛顿大学、中国电信人工智能研究院（TeleAI）、伽马智能（Gamma Robotics） |
| 论文版本 | v2 · 2026-10-10 |
| 代码 | [官方仓库](https://github.com/breez3young/VJEPA-Policy) |
| 许可 | MIT 源码；任务 checkpoint 尚未公开 |

## 为什么重要

冻结 V-JEPA 2.1 视觉编码器与 T5，联合学习未来 latent predictor 和流匹配动作专家；DROID 无动作标签的预测器预训练可提高同等下游训练预算下的泛化。 这一设计应与直接输出实时关节控制或生成未来像素的模型区分，部署时需核对真实输入输出、评测条件与系统时延。

## 核心原理

默认 V-JEPA 2.1 ViT-L 和 T5-XXL 冻结；每相机两帧作为 context tubelet，训练期完整 clip 产生未来监督；推理期未来 query 仅由已观测 context、指令、本体状态和学习到的位置提示预测。24 层 1024 宽 future predictor 与 24 层 512 宽 action expert 采用共享注意力接口，future/context 双向交换，动作专家读取 predictor 的 context K/V 并迭代生成 action chunk。损失为 latent L1 与 flow matching 速度 MSE；0.9B policy 参数中 0.6B 可训练，不能把冻结语言编码器和外部数据处理都等同为 0.9B 内存。

### 流程总览

```mermaid
flowchart LR
  n0["历史 RGB 与指令和本体状态"] --> n1["冻结 V-JEPA 2.1 与 T5"]
  n1["冻结 V-JEPA 2.1 与 T5"] --> n2["future query predictor"]
  n2["future query predictor"] --> n3["context K/V"]
  n3["context K/V"] --> n4["流匹配动作专家"]
  n4["流匹配动作专家"] --> n5["动作块执行"]
```

## 预测器预训练的评测对比

| 评测 | 从头训练 predictor | DROID predictor 预训练 |
|---|---:|---:|
| LIBERO | 97.25% | 98.70% |
| LIBERO-Plus | 79.25% | 91.50% |
| RoboCasa-GR1 24 tabletop | 50.92% | 55.58% |
| 真机 Table Cleanup | 11/20 | 15/20 |
| 真机 Saucer Racking | 7/20 | 17/20 |

LIBERO 40×50 episodes、1693 demos、21360 updates；Plus 原 checkpoint 直接测试 10030 扰动任务；GR1 24×50。真机天机 Marvin 2×7DoF + 双夹爪，四 RGB 相机，32×16D joint/gripper chunk，任务上限 120s。DROID 15Hz→5Hz，每 clip 2 context+8 future frames，双视图 256px，100k updates、8 GPUs、batch192，含语言与 proprio 不含 action label。RTX4090 三视图合成输入动作核心 178.17ms、P95 186.81ms、峰值 4.66GiB（FastWAM 202.51ms/12.74GiB），排除传感、IPC、后处理及电机时延。

上述实验均为作者报告，未独立复现。

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant P0 as LIBERO client
  participant P1 as WebsocketPolicyServer
  participant P2 as VJEPAPolicyServing
  participant P3 as 视觉编码 / predictor KV
  participant P4 as action expert / chunk
  P0->>P1: 请求 / 输入
  P1->>P2: 编码或检索
  P2->>P3: 批量推演或执行
  P3->>P4: 返回候选或验证
  P4-->>P0: 返回结果
```

该图根据公开运行入口与关键实现路径绘制，未实际执行完整 benchmark。

## 工程实践

release 分支含 scripts/train_vjepa_policy_fresh_packed48.sh、train_vjepa_policy_droid_init.sh 和 predictor-only pretrain；VJEPAPolicy.forward 先 no_grad 编码 target/context，再 predictor 取 K/V、action_expert 返回预测/目标速度，mask padding、合成两损失。LIBERO evaluate_policy.sh 启动 serve_policy.py 的 VJEPAPolicyServing 与 WebsocketPolicyServer，client 读取仿真观测、请求 action chunk 并执行。没有公开作者任务 checkpoint，需自行训练后使用。

## 局限与风险

预训练提高同等下游预算，但总计算不相等；真机分任务训练、各 baseline fine-tuning 预算不同，不是严格样本效率对比或零样本真机通用策略。模型卡列 LIBERO/GR1 和 DROID predictor checkpoint 均待发布；不能直接拉取作者策略跑推理。4090 核心延迟不等于机器人控制频率。

## 结论

冻结 V-JEPA 2.1 视觉编码器与 T5，联合学习未来 latent predictor 和流匹配动作专家；DROID 无动作标签的预测器预训练可提高同等下游训练预算下的泛化。

- 明确区分 V-JEPA Policy 与动作条件 CEM 世界模型：它直接生成动作块。
- 保留显式 future loss；去掉 loss 的 LIBERO-Plus 仅 68.81%，完整 79.25%。
- DROID 未用动作标签，不代表不需要下游带动作标签的示范。

## 关联页面

- [VLA：图像、语言、本体状态与动作生成接口](../methods/vla.md)
- [generative-world-models](../methods/generative-world-models.md)
- [world-action-models](../concepts/world-action-models.md)
- [vjepa2](./paper-vjepa2.md)

- [对应纵深路线](../../roadmap/depth-wam.md)

## 推荐继续阅读

- [原论文](https://arxiv.org/abs/2609.37250)
- [官方项目页](https://breez3young.github.io/vjepa-policy/)
- [官方实现](https://github.com/breez3young/VJEPA-Policy)

## 参考来源

- [论文归档](../../sources/papers/vjepa_policy_arxiv_2609_37250.md)
- [官方仓库核查](../../sources/repos/vjepa-policy.md)
- [项目页核查](../../sources/sites/vjepa-policy.md)
