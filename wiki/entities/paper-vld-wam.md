---
type: entity
title: "Beyond Generative Modeling（VLD-WAM）｜用视觉潜动态学习机器人动作"
project_id: vld-wam
arxiv: "2612.07087"
project: https://robbyant-research.github.io/VLD-WAM/
code: https://github.com/robbyant-research/VLD-WAM
tags: [paper, robotics, manipulation, world-action-model, flow-matching]
status: complete
updated: 2026-12-11
original:
  - ../../sources/papers/vld-wam.md
  - ../../sources/repos/robbyant-vld-wam.md
sources:
  - ../../sources/papers/vld-wam.md
  - ../../sources/repos/robbyant-vld-wam.md
related:
  - ../methods/generative-world-models.md
  - ../methods/action-chunking.md
  - ../tasks/manipulation.md
summary: "VLD-WAM 以冻结视觉教师的跨帧特征差分作为训练监督，在混合 Transformer 中前馈预测变化并与流匹配动作建模耦合；推理不生成未来图像，RoboCasa-GR1 82.2%、LIBERO-Plus 85.7% 均为仿真。"
---

# Beyond Generative Modeling: Harnessing Visual Latent Dynamics for Action Learning｜VLD-WAM：用视觉潜动态学习机器人动作

## 一句话定义

VLD-WAM 用视觉特征的时间差分训练[操作](../tasks/manipulation.md)策略：要学习“场景里什么在变化”，不必先学会生成未来画面。

## 英文缩写速查

| 缩写 | 英文全称 | 语境 |
| --- | --- | --- |
| VLD | Visual Latent Dynamics | 冻结视觉教师输出的跨帧特征差 |
| WAM | World-Action Model | 联合建模场景与动作的策略 |
| MoT | Mixture of Transformers | 视觉与动作流分工，并通过注意力耦合 |
| EEF | End Effector | 末端姿态监督与部署动作尺度的区别 |
| VLM | Vision-Language Model | 从当前图像与指令提取语义 |

## 为什么重要

[生成式世界模型](../methods/generative-world-models.md)常用去噪过程学习未来观测，但去噪时间不是现实运动的物理时间；视频逼真也不保证对当前动作有用。差分目标减少共同的静态内容，让监督更多反映手、目标物及接触区域的变化，同时保留独立动作解码。

## 核心机制

用冻结视觉教师分别提取当前与后续观测特征，在每个视角内计算差分，作为停止梯度的监督目标。默认教师 LingBot-Vision、语义编码器 Qwen3-VL-2B；视觉流前馈预测变化，动作流借助视觉流的隐藏表示做流匹配，两支共享注意力但不是一个像素输出。部署只读当前帧，视觉流仍提供上下文预填充，但不使用未来帧或差分输出头；动作流依然迭代生成[动作块](../methods/action-chunking.md)。

```mermaid
flowchart LR
  C["当前图像及指令"] --> E["视觉特征与语义"]
  F["未来图像，仅训练"] --> Z["冻结教师计算目标差分"]
  E --> V["视觉流前馈"]
  Z -. 训练监督 .-> V
  V --> A["动作流匹配"]
  A --> U["执行动作块"]
```

## 工程实践：源码运行时序

LIBERO 实现用 `evaluation/libero/model2libero_interface.py` 以动作块频率向 `evaluation/server/server.py` 请求；`model/vld_wam_ff.py` 计算当前教师特征及语义条件，`model/gr00t_dit/action_head.py` 在支持的评估配置下创建请求内 KV 缓存，迭代动作 token，返回归一化动作。客户端反归一化后的前 6 维是移动/旋转，夹爪通道不按相同 min-max 变换，环境逐步消费动作。

### 源码运行时序图

```mermaid
sequenceDiagram
  participant C as LIBERO 客户端
  participant S as WebSocket 策略服务
  participant P as 前馈 VLD 策略
  participant A as 动作头
  C->>S: 图像、指令与可选状态
  S->>P: 调用 predict_action
  P->>A: 当前视觉和语义条件
  A->>A: 预填充上下文并迭代采样
  A-->>S: 归一化动作块
  S-->>C: 回传动作块
  C->>C: 反归一化并逐步送入仿真
```

## 实验与评测

| 场景 | 作者结果 | 边界 |
| --- | --- | --- |
| RoboCasa-GR1 | DiT-L 82.2% | 1,000 示范/任务；100 示范/任务时为 72.3% |
| LIBERO / LIBERO-Plus | DiT-L 98.4% / 85.7% | NowWAM 的 LIBERO-Plus 为 87.7%，并非领先全部对照 |
| RoboTwin 2.0 | DiT-L 83.3% 干净→干净，27.9% 干净→随机 | 仅干净演示训练；随机化后的绝对成功率仍低 |
| 受控请求延迟 | DiT-B 54.8 ms、DiT-L 57.6 ms | RTX 5880 Ada、单样本、动作块口径；不是传感到执行器时延 |

## 与其他工作对比

作者在 RoboCasa-GR1 的 100 示范/任务设置对比了差分前馈与静态/未来特征目标，也对照了视觉去噪。在表 6 固定 FLUX.2 VAE 潜空间时，使用预训练 FLUX.2 DiT 的前馈版为 66.0%，去噪版为 56.0%；更紧凑的 VLD-WAM 前馈版为 68.7%。这说明此设置下预测目标和骨干同样重要，而不是预训练普遍无效。

## 结论

在这一组实验中，跨帧差分比直接预测当前或未来特征更有利于动作学习，前馈视觉预测可作为视觉去噪的替代方案；并不是所有视觉预测都应删除。

## 局限与风险

没有真机成功率结论。附录指出大幅相机变化与异常初始状态仍困难。运行四组权重需要各自的配置、归一化统计和本地 VLM/视觉教师；文档中的推理延迟也不能直接换算成真机闭环频率。本次只核对源码与公开权重文件清单。

## 关联页面

- [生成式世界模型](../methods/generative-world-models.md) · [动作块](../methods/action-chunking.md) · [机器人操作](../tasks/manipulation.md)

## 参考来源

- [作者预印本](../../sources/papers/vld-wam.md) · [固定提交源码归档](../../sources/repos/robbyant-vld-wam.md)

## 继续阅读

- [项目介绍](https://robbyant-research.github.io/VLD-WAM/) · [四组权重](https://huggingface.co/Robbyant-Research/VLD-WAM)
