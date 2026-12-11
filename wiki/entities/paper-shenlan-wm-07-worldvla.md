---
type: entity
tags: [paper, world-models, shenlan-survey, open-source, alibaba, zju]
status: complete
updated: 2026-12-11
arxiv: "2506.21539"
venue: "—"
institutions:
  - alibaba
summary: "VLA 与世界模型单框架双向增强（WorldVLA, arXiv:2506.21539，达摩院）；后续 RynnVLA-002 在此基础上补入离散动作块注意力掩码与并行连续动作头。"
original: ../../sources/papers/shenlan_wm_survey_07_worldvla.md
sources:
  - ../../sources/papers/shenlan_wm_survey_07_worldvla.md
  - ../../sources/papers/shenlan_world_models_15_reference_catalog.md
  - ../../sources/blogs/wechat_shenlan_world_models_15_open_source_2026.md
related:
  - ./alibaba.md
  - ./paper-rcl-2511-17502-rynnvla-002-a-unified-vision-language-action-and.md
  - ../overview/world-models-15-open-source-technology-map.md
  - ../overview/world-models-route-02-joint.md
  - ../overview/robot-world-models-training-loop-taxonomy.md
  - ../methods/generative-world-models.md
  - ../concepts/world-action-models.md
---

# WorldVLA / RynnVLA-002

**WorldVLA / RynnVLA-002** 收录于 [深蓝具身智能 · 世界模型 15 开源项目专题](https://mp.weixin.qq.com/s/KZT8sI4n7GvHWyM20wN3gg) **第 07/15** 篇，归类为 **02 联合架构**。

## 一句话定义

VLA 与世界模型单框架双向增强；RynnVLA-002 工程化连续动作与注意力掩码。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLA | Vision-Language-Action | 视觉-语言-动作多模态基础策略方向 |
| WM | World Model | 基于历史图像与动作条件预测未来视觉观测的世界模型 |
| VQ-GAN | Vector Quantized Generative Adversarial Network | Chameleon 底座将图像离散为 token 的编码与解码器 |

## 为什么重要

- VLA 与世界模型单框架双向增强；RynnVLA-002 工程化连续动作与注意力掩码。
- 属于 [世界模型 15 项目地图](../overview/world-models-15-open-source-technology-map.md) **路线 02**。

## 流程总览

```mermaid
flowchart TD
  I["Chameleon 初始化的统一自回归模型"] --> TK["三类 tokenizer：<br/>图像 VQ-GAN、文本 BPE、动作（每维 256 bin，共 7 token）<br/>全部离散为 token"]
  TK --> AD["动作模型数据：文本指令 + 历史图像 → 动作 token<br/>只对动作 token 算 L_action"]
  TK --> WD["世界模型数据：当前图像 + 动作 → 下一帧图像 token<br/>只对生成图像 token 算 L_world"]
  AD --> AM["动作 chunk 注意力掩码：<br/>当前动作不可见先前动作"]
  WD --> WM["世界模型：常规因果掩码"]
  AM --> L["混合训练 L = L_action + α · L_world"]
  WM --> L
  L --> O["同一模型既输出动作，也预测未来帧"]
```

图依据：论文 §3.2–3.3 / Fig. 2、Fig. 3、式 (4)。

## 核心机制（归纳）

### 1）策展导读要点

未来观测与动作在同一扩散/自回归骨干中联合建模，减少级联误差累积；适合端到端 VLA/操控闭环。

### 2）策展导读要点

VLA 与世界模型单框架双向增强；RynnVLA-002 工程化连续动作与注意力掩码。

## 工程实践

- 在工程复现与系统集成中需明确实时预算、硬件接口/仿真环境版本与安全保护阈值，并按目标平台标定关键超参。

### 源码运行时序图

对应官方仓库 [`alibaba-damo-academy/WorldVLA@e548ccc`](https://github.com/alibaba-damo-academy/WorldVLA/tree/e548ccc)（升级集成至 RynnVLA-002；包含评测主控 `rynnvla-002/eval_solver_libero_continous_w_state.py`、`ChameleonXLLMXForConditionalGeneration_ck_action_head` 与 `rynnvla-002/libero_util/run_libero_eval.py`）。以下按 LIBERO 连续动作带状态评估入口展示运行链路：

```mermaid
sequenceDiagram
    autonumber
    actor CLI as 评测脚本入口
    participant Solver as "eval_solver_libero_continous_w_state.py (Solver)"
    participant Model as "ChameleonXLLMXForConditionalGeneration_ck_action_head"
    participant Env as "libero_util/libero_utils.py (LIBERO Env)"

    CLI->>Solver: 初始化分布式状态与 Checkpoint
    Solver->>Env: 根据任务集加载 LIBERO 环境与初始状态
    loop 闭环控制步
        Env-->>Solver: 返回观测图像与本体状态 (ItemProcessor 预处理)
        Solver->>Model: 前向生成动作块或世界预测状态 (get_action_Chameleon_dis_awm_ck_continous_action)
        Model-->>Solver: 输出归一化连续动作块 (反归一化/夹爪映射)
        Solver->>Env: 步进仿真并记录 rollout 视频与成功率
    end
```

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 07/15 |
| 路线 | 02 联合架构 |
| 出处 | — |
| 文内引用 | 180（2026-06-02，策展） |
| arXiv | [2506.21539](https://arxiv.org/abs/2506.21539) |

## 结论

**WorldVLA 站在级联的对面：把世界模型与 VLA 收进同一骨干做双向增强，用联合建模换掉级联的误差累积。**

- 起作用的机制是 **单框架联合建模**——未来观测与动作在同一扩散/自回归骨干中一起建模，适合端到端 VLA / 操控闭环。
- RynnVLA-002 是它的工程化落点：连续动作与注意力掩码属于「让联合建模真正跑起来」的实现层，而非架构层的新意。
- 本页为 **清单索引策展编译**，量化 benchmark、消融与实机指标以原文 PDF / 项目页为准；复现前核对 License 与权重。

## 实验与评测

- 本页在公众号/survey **策展编译**基础上补充机制归纳；**量化 benchmark、消融与实机指标以原文 PDF / 项目页为准**（链接见 [参考来源](#参考来源)）。
- 与同栈姊妹篇对照时，请回到对应 **技术地图 / 42 篇栈 / BFM 地图 / VLN 地图** 总览中的实验段落。

## 与其他工作对比

- 与 [world-models-15-open-source-technology-map](../overview/world-models-15-open-source-technology-map.md)、[world-models-route-02-joint](../overview/world-models-route-02-joint.md)、[robot-world-models-training-loop-taxonomy](../overview/robot-world-models-training-loop-taxonomy.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 常见误区与局限

1. 开源 WM 项目的引用量与 **控制一致性/下游任务增益** 无简单线性关系；复现前需核对 License 与权重。

## 关联页面

- [阿里巴巴（Alibaba）](./alibaba.md) — 所属公司研发全景（达摩院 Rynn 系列演进起点）
- [RynnVLA-002（独立后续节点）](./paper-rcl-2511-17502-rynnvla-002-a-unified-vision-language-action-and.md) — 达摩院 `arXiv:2511.17502` 工程化与连续 Action Transformer 升级篇
- [视觉–语言–动作模型](../methods/vla.md) — 延伸阅读，了解视觉与语言条件化动作
- [生成式世界模型](../methods/generative-world-models.md) — 延伸阅读，了解未来状态的建模
- 路线 hub：[world-models-route-02-joint.md](../overview/world-models-route-02-joint.md)
- 总地图：[world-models-15-open-source-technology-map.md](../overview/world-models-15-open-source-technology-map.md)
- 原始 source：[shenlan_wm_survey_07_worldvla.md](../../sources/papers/shenlan_wm_survey_07_worldvla.md)

## 参考来源

- [shenlan_wm_survey_07_worldvla.md](../../sources/papers/shenlan_wm_survey_07_worldvla.md)
- [shenlan_world_models_15_reference_catalog.md](../../sources/papers/shenlan_world_models_15_reference_catalog.md)
- [wechat_shenlan_world_models_15_open_source_2026.md](../../sources/blogs/wechat_shenlan_world_models_15_open_source_2026.md)
- [arXiv PDF](https://arxiv.org/pdf/2506.21539)：已通读方法部分（实验与附录以略读为准）：§3 Methods（3.1 问题形式化、3.2 架构、3.3 训练策略与注意力掩码）、Fig. 3

## 推荐继续阅读

- [arXiv:2506.21539](https://arxiv.org/abs/2506.21539) — 论文全文
- [深蓝具身智能原文](https://mp.weixin.qq.com/s/KZT8sI4n7GvHWyM20wN3gg)
