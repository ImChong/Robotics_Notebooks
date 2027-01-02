---

type: entity
tags: [paper, humanoid, rl, motion-control, body-system-stack, bfm, behavior-foundation-model, vla, beingbeyond, pku]
status: complete
updated: 2027-01-02
arxiv: "2511.19236"
venue: "2025 · arXiv"
summary: "SENTINEL：语言–全身动作端到端映射；在 RL 身体系统栈属视觉闭环/任务接口层，在 BFM 谱系属 hierarchical control。"
related:
  - ../overview/humanoid-rl-motion-control-body-system-stack.md
  - ../overview/humanoid-amp-motion-prior-survey.md
  - ../overview/bfm-41-papers-technology-map.md
  - ../overview/bfm-category-05-hierarchical-control.md
  - ../concepts/behavior-foundation-model.md
  - ../methods/vla.md
original:
  - ../../sources/papers/humanoid_rl_stack_31_sentinel_a_fully_end_to_end_language_action_mode.md
sources:
  - ../../sources/papers/humanoid_rl_stack_31_sentinel_a_fully_end_to_end_language_action_mode.md
  - ../../sources/papers/humanoid_rl_stack_42_catalog.md
  - ../../sources/papers/bfm_awesome_sentinel_arxiv_2511_19236.md
  - ../../sources/papers/bfm_awesome_41_catalog.md
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_rl_motion_survey.md
  - ../../sources/blogs/wechat_embodied_ai_lab_bfm_41_papers_survey.md
authors:
  - "Yuxuan Wang"
  - "Haobin Jiang"
  - "Shiqing Yao"
  - "Ziluo Ding"
  - "Zongqing Lu"
---

# SENTINEL

**SENTINEL**（*A Fully End-to-End Language-Action Model for Humanoid Robots*，arXiv:2511.19236）将自然语言与本体感知直接映射到全身低层动作。

> 署名核对（2027-01-02）：[arXiv:2511.19236v1 作者元数据](https://arxiv.org/abs/2511.19236v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

SENTINEL 直接把自然语言和本体感知映射到全身低层动作。它看起来是这批论文里最“端到端”的方向之一。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略的范式 |
| BFM | Behavior Foundation Model | 大规模行为数据预训练的可复用全身行为先验 |
| VLA | Vision-Language-Action | 视觉–语言–动作统一建模的机器人策略范式 |

## 为什么重要

- 在 [人形 RL 身体系统栈](../overview/humanoid-rl-motion-control-body-system-stack.md) 中属于 **04 视觉闭环 · 任务接口 · 世界模型**（#31/42）。
- SENTINEL 直接把自然语言和本体感知映射到全身低层动作。它看起来是这批论文里最“端到端”的方向之一。
- 但读细之后会发现，它并没有绕过运动控制。它先训练一个能跟踪人类动作的全身控制器，然后用这个控制器在仿真里 rollout，得到机器人自己的 state-action trajectories，再用语言标注训练 language-action model。
- 也就是说，SENTINEL 的监督信号不是“人体应该怎么动”，而是“机器人在动力学里实际能怎么动”。

## 流程总览

```mermaid
flowchart TD
  subgraph S1["阶段 1：WBC 训练与数据采集"]
    HM["带语言描述的人体动作数据"] --> RT["重定向到机器人"]
    RT --> WBC["全身控制器 MoE 策略<br/>PPO + IsaacLab"]
    WBC --> SIM["仿真 rollout<br/>域随机化"]
    SIM --> DS["语言-动作数据集<br/>语言 + 机器人 state-action 轨迹"]
  end
  subgraph S2["阶段 2：行为克隆预训练"]
    CLIP["CLIP 文本编码器"] --> ENC["Language-State Encoder<br/>Transformer，输入语言 + 多尺度状态历史"]
    ENC -->|"KV cache"| AE["Action Expert<br/>flow matching Transformer 解码器"]
    ENC --> DONE["Done Prediction<br/>MLP 头"]
    AE --> CH["动作块 action chunk<br/>含动作与下一步状态预测"]
  end
  subgraph S3["阶段 3：残差后训练"]
    RES["残差动作头<br/>PPO，冻结 LA 模型"]
  end
  DS --> ENC
  DS --> AE
  CH --> RES
  RES --> ACT["最终动作 = 动作 + 残差<br/>执行前 K 步，滚动重新生成"]
  DONE -.->|"连续多个 chunk 概率超阈值则终止"| ACT
  ACT --> ROBOT["人形机器人<br/>29 DoF 目标"]
```

图依据：论文 §4.1–§4.2 / Fig.1。

## 核心信息

| 字段 | 内容 |
|------|------|
| 论文 | <https://arxiv.org/abs/2511.19236> |
| 机构 | 北京大学；BeingBeyond |

### 在 42 篇 RL 运动控制身体系统栈中

| 字段 | 内容 |
|------|------|
| 编号 | 31/42 |
| 系统栈层 | 04 视觉闭环 · 任务接口 · 世界模型 |
| 索引来源 | [具身智能研究室 · 42 篇 humanoid RL 运动控制长文](https://mp.weixin.qq.com/s/hz9JXtJeUPRfUGzfD-pZuA) |

### 在 BFM 41 篇技术地图中

| 字段 | 内容 |
|------|------|
| 编号 | 34/41 |
| 分组 | 05 Hierarchical control |
| 索引来源 | [awesome-bfm-papers](https://github.com/friedrichyuan/awesome-bfm-papers) |

## 核心机制（归纳）

### 1）策展导读要点

SENTINEL 直接把自然语言和本体感知映射到全身低层动作。它看起来是这批论文里最“端到端”的方向之一。

### 2）策展导读要点

但读细之后会发现，它并没有绕过运动控制。它先训练一个能跟踪人类动作的全身控制器，然后用这个控制器在仿真里 rollout，得到机器人自己的 state-action trajectories，再用语言标注训练 language-action model。

### 3）策展导读要点

也就是说，SENTINEL 的监督信号不是“人体应该怎么动”，而是“机器人在动力学里实际能怎么动”。

### 4）策展导读要点

论文用 Transformer + flow matching action head 预测 action chunk，并用 residual action head 做后训练，提升真实部署和扰动下稳定性。它还讨论了长期观测、done prediction、classifier-free guidance、action chunk horizon 等细节。

## 工程实践

- **部署与复用边界：** 该节点当前无可独立执行的官方源码入口；工程对照应结合原文公开协议、评测条件与关联组件核验。

### 源码运行时序图

**不适用**：已核对 arXiv:2511.19236 全文及参考来源，原文及公开主页均未提供可独立运行与核验的官方源码仓库入口。

## 结论

**SENTINEL 的「端到端」是接口层面的端到端，而不是绕过运动控制：它把已训好的全身跟踪控制器当数据生成器，监督信号因此是「机器人在动力学里实际能怎么动」，而非「人体应该怎么动」。**

- 真正起作用的是数据链路：先训能跟踪人类动作的全身控制器 → 在仿真里 rollout 得到机器人自己的 state-action 轨迹 → 加语言标注训练 language-action model。
- 实现侧靠 Transformer + flow matching action head 预测 action chunk，再用 residual action head 做后训练，换取真实部署与扰动下的稳定性。
- 适用边界：它解决的是语言到全身动作的 **接口与预测**，底层 WBC 能力仍是前置依赖，不会被这类条目自动替代。
- 本页为策展编译级：量化 benchmark、消融与实机指标须回到原文；栈内定位见 [humanoid-rl-motion-control-body-system-stack.md](../overview/humanoid-rl-motion-control-body-system-stack.md)（04 视觉闭环·任务接口·世界模型）与 [bfm-41-papers-technology-map.md](../overview/bfm-41-papers-technology-map.md)（05 hierarchical control）。

## 常见误区与局限
1. VLA/世界模型条目解决 **接口与预测**，不自动替代已封装的底层 WBC 能力。

## 实验与评测

- 本页在公众号/survey **策展编译**基础上补充机制归纳；**量化 benchmark、消融与实机指标以原文 PDF / 项目页为准**（链接见 [参考来源](#参考来源)）。
- 与同栈姊妹篇对照时，请回到对应 **技术地图 / 42 篇栈 / BFM 地图 / VLN 地图** 总览中的实验段落。

## 与其他页面的关系

- VLA 语境：[vla.md](../methods/vla.md)
- RL 身体系统栈：[humanoid-rl-motion-control-body-system-stack.md](../overview/humanoid-rl-motion-control-body-system-stack.md)
- BFM 技术地图：[bfm-41-papers-technology-map.md](../overview/bfm-41-papers-technology-map.md)
- BFM 概念：[behavior-foundation-model.md](../concepts/behavior-foundation-model.md)
- 端到端语言控制对照：[ADAPT（文本驱动人形）](./paper-adapt-text-driven-humanoid.md) — 帧级扩散先验 + 残差，论文将其列为 clip 级 caption 路线的对照（arXiv:2609.00677）

## 关联页面

- [强化学习](../methods/reinforcement-learning.md)：了解奖励驱动的策略学习。

## 参考来源

- [humanoid_rl_stack_31_sentinel_a_fully_end_to_end_language_action_mode.md](../../sources/papers/humanoid_rl_stack_31_sentinel_a_fully_end_to_end_language_action_mode.md) — 42 篇栈策展摘录
- [humanoid_rl_stack_42_catalog.md](../../sources/papers/humanoid_rl_stack_42_catalog.md) — 42 篇总表
- [bfm_awesome_sentinel_arxiv_2511_19236.md](../../sources/papers/bfm_awesome_sentinel_arxiv_2511_19236.md) — awesome-bfm 策展摘录
- [bfm_awesome_41_catalog.md](../../sources/papers/bfm_awesome_41_catalog.md) — 41+10 总表
- [wechat_embodied_ai_lab_humanoid_rl_motion_survey.md](../../sources/blogs/wechat_embodied_ai_lab_humanoid_rl_motion_survey.md) — RL 运动控制微信公众号编译导读
- [wechat_embodied_ai_lab_bfm_41_papers_survey.md](../../sources/blogs/wechat_embodied_ai_lab_bfm_41_papers_survey.md) — BFM 41 篇微信公众号编译导读
- 原始抓取：[wechat_humanoid_rl_42_survey_2026-05-26.md](../../sources/raw/wechat_humanoid_rl_42_survey_2026-05-26.md)
- 论文：<https://arxiv.org/abs/2511.19236>
- [arXiv PDF](https://arxiv.org/pdf/2511.19236)：已通读方法部分（实验与附录以略读为准）：§3 Preliminary、§4.1 数据构建、§4.2 模型与残差后训练、§4.3 模态扩展

## 推荐继续阅读

- [42 篇 RL 运动控制（微信公众号）](https://mp.weixin.qq.com/s/hz9JXtJeUPRfUGzfD-pZuA)
- [awesome-bfm-papers](https://github.com/friedrichyuan/awesome-bfm-papers) — 完整列表与数据集表
- [A Survey of Behavior Foundation Model](https://arxiv.org/abs/2506.20487) — TPAMI 2025 综述
