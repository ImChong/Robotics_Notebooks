---
type: entity
tags: [paper, egocentric, ego-survey, embodied-ai, stanford]
status: complete
updated: 2027-01-02
arxiv: "2605.30282"
code: "https://zuo-kuangji.github.io/Gaze2Act/"
summary: "将人类第一视角 gaze 映射到机器人视角，作为 VLA 条件输入，补语言难以精确描述的空间意图。"
original: ../../sources/papers/ego_survey_05_gaze2act.md
sources:
  - ../../sources/papers/ego_survey_05_gaze2act.md
  - ../../sources/blogs/wechat_embodied_ai_lab_ego_9_papers_survey.md
  - ../../sources/papers/ego_9_papers_catalog.md
related:
  - ../overview/ego-9-papers-technology-map.md
  - ../overview/ego-category-02-human-to-robot.md
  - ../methods/vla.md
authors:
  - "Kuangji Zuo"
  - "Gen Li"
  - "Bofan Lyu"
  - "Yanshuo Lu"
  - "Boyu Ma"
  - "Shijia Han"
  - "Xinyu Zhou"
  - "Xichen Yuan"
  - "Chuhao Zhou"
  - "Jiaqi Bai"
  - "Geng Li"
  - "Jianfei Yang"
---

# Gaze2Act

**Gaze2Act** 收录于 [具身智能研究室 · Ego 9 篇专题](https://mp.weixin.qq.com/s/4JQ1xa-cJ7J1ep_e4txNnA) **第 05/9** 篇，归类为 **02 人→机器人**。

> 署名核对（2027-01-02）：[arXiv:2605.30282v1 作者元数据](https://arxiv.org/abs/2605.30282v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

将人类第一视角 gaze 映射到机器人视角，作为 VLA 条件输入，补语言难以精确描述的空间意图。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLA | Vision-Language-Action | 视觉-语言-动作多模态基础策略方向 |
| Ego | Egocentric Vision | 第一人称视角感知与控制 |
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略的范式 |

## 为什么重要

- 很多时候，人不一定能把意图说清楚。桌上有几个相似杯子，语言很难精确描述“拿左前方那个杯子的边缘”；但人看向哪里，往往已经透露了目标和动作区域。
- Gaze2Act 做的事情，是把人的第一视角 gaze 映射到机器人视角里，再作为 VLA 策略的条件输入。这样一来，人和机器人之间的交互就不只靠语言，而多了一条更自然的意图通道。

## 流程总览

```mermaid
flowchart TD
    A[AR/XR 眼镜第一视角图像 + 注视点 g_t] --> B["跨视角 gaze grounding（免训练、免标定）"]
    R[机器人观测 o_t] --> B
    B --> C["粗粒度匹配：SAM3 分割参考物体<br/>DINOv3 多层特征余弦相似度选出目标 mask m_t"]
    C --> D["细粒度匹配：g_t 邻域特征<br/>在 m_t 内求 argmax 得注视点 p_t"]
    D --> E["感知层 gaze prompting<br/>在 o_t 上叠加物体轮廓 + 高斯热图"]
    D --> F["动作层 gaze token<br/>位置 sin 编码 + DINOv3 ViT-S+ 目标裁剪 CLS，线性融合"]
    E --> G[冻结 Eagle2 VLM<br/>输入：语言指令 + 带提示的观测 + 本体状态]
    G --> H[DiT 动作头<br/>原 VLM cross-attention 路径]
    F --> I[零初始化解耦 gaze cross-attention 路径]
    I --> H
    H --> J[去噪生成动作块]
```

图依据：论文 §3.1–§3.4 / Fig.2。

## 核心机制（归纳）

### 1）策展导读要点

很多时候，人不一定能把意图说清楚。桌上有几个相似杯子，语言很难精确描述“拿左前方那个杯子的边缘”；但人看向哪里，往往已经透露了目标和动作区域。

### 2）策展导读要点

Gaze2Act 做的事情，是把人的第一视角 gaze 映射到机器人视角里，再作为 VLA 策略的条件输入。这样一来，人和机器人之间的交互就不只靠语言，而多了一条更自然的意图通道。

### 3）策展导读要点

对于机器人来说，真正难的常常不是“听懂拿杯子”，而是知道到底拿哪个、从哪里接近、什么时候目标变了。视线就是一种低负担、高密度的信号。

## 工程实践

### 源码运行时序图

**不适用**：官方入口 https://github.com/zuo-kuangji/Gaze2Act 经核查仅包含项目静态主页或占位说明，未提供可独立运行的训练/推理代码入口。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 05/9 |
| 分组 | 02 人→机器人 |
| 出处 | 2026 · arXiv |
| 论文/项目 | <https://arxiv.org/abs/2605.30282> |
| 代码/项目 | <https://zuo-kuangji.github.io/Gaze2Act/> |

## 结论

**Gaze2Act 的定位是给 VLA 补一条语言之外的意图通道：把人的第一视角 gaze 跨视角映射到机器人视角，再作为策略的条件输入。**

- 它解决的不是「听懂拿杯子」，而是**拿哪个、从哪里接近、目标什么时候变了**——这类空间指代语言难以精确描述，而视线是低负担、高密度的信号。
- 关键机制是跨视角映射：gaze 必须先落到机器人视角里才谈得上作为条件输入，这一步不是可选的预处理，而是方法成立的前提。
- 适用边界：输入前提是人在场持续提供注视信号，因此天然属于「02 人→机器人」的协作/示教场景（见[分类 hub](../overview/ego-category-02-human-to-robot.md)），不覆盖无人监督的自主闭环。
- 风险提示：Ego 视频不天然等于机器人策略数据，仍需重建、对齐、重定向与物理过滤；本页为清单索引归纳，量化指标以原文 PDF 与项目页 <https://zuo-kuangji.github.io/Gaze2Act/> 为准。

## 实验与评测

- 本页在公众号/survey **策展编译**基础上补充机制归纳；**量化 benchmark、消融与实机指标以原文 PDF / 项目页为准**（链接见 [参考来源](#参考来源)）。
- 与同栈姊妹篇对照时，请回到对应 **技术地图 / 42 篇栈 / BFM 地图 / VLN 地图** 总览中的实验段落。

## 与其他工作对比

- 与 [ego-9-papers-technology-map](../overview/ego-9-papers-technology-map.md)、[ego-category-02-human-to-robot](../overview/ego-category-02-human-to-robot.md)、[vla](../methods/vla.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 常见误区与局限

1. Ego 视频不会天然等于机器人策略数据；须经过重建、对齐、重定向与物理过滤。

## 关联页面

- 技术地图：[ego-9-papers-technology-map.md](../overview/ego-9-papers-technology-map.md)
- 分类 hub：[ego-category-02-human-to-robot.md](../overview/ego-category-02-human-to-robot.md)
- 原始 source：[ego_survey_05_gaze2act.md](../../sources/papers/ego_survey_05_gaze2act.md)
- [VLA（Vision-Language-Action）](../methods/vla.md)：Gaze2Act 将跨视角对齐的人类注视点作为感知提示与动作 token 注入 VLA 模型，以视觉视线补充语言难以精确表达的空间目标意图。
- [Manipulation](../tasks/manipulation.md)：Gaze2Act 针对多相似物体场景下的精细操作任务，利用第一视角注视线索帮助机械臂明确抓取目标与接近部位。

## 参考来源

- [ego_survey_05_gaze2act.md](../../sources/papers/ego_survey_05_gaze2act.md) — Ego 9 篇策展摘录
- [ego_9_papers_catalog.md](../../sources/papers/ego_9_papers_catalog.md) — 9 篇总表
- [wechat_embodied_ai_lab_ego_9_papers_survey.md](../../sources/blogs/wechat_embodied_ai_lab_ego_9_papers_survey.md) — 微信公众号编译导读
- 论文/项目：<https://arxiv.org/abs/2605.30282>
- [arXiv PDF](https://arxiv.org/pdf/2605.30282)：已通读方法部分（实验与附录以略读为准）：§3.1–§3.4、Fig.2

## 推荐继续阅读

- [Ego 9 篇技术地图](../overview/ego-9-papers-technology-map.md)
- [人形 RL 身体系统栈](../overview/humanoid-rl-motion-control-body-system-stack.md)
