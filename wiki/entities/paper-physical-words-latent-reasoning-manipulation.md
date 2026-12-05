---
type: entity
title: "Physical Words: A Vocabulary for Structuring Latent Reasoning in Robot Manipulation | 用物理词组织机器人操作的潜在推理"
venue: arXiv
tags:
  - paper
  - vla
  - manipulation
  - nvidia
  - pku
  - berkeley
status: complete
updated: 2026-12-05
arxiv: "2610.26854"
project_id: physical-words-latent-reasoning-manipulation
project: https://nvidia-isaac.github.io/video_to_data/physicalword/
related:
  - ../overview/senlanke-weekly-2026-10-19-23-manipulation-technology-map.md
  - ../tasks/manipulation.md
  - ../methods/vla.md
  - ../overview/embodied-station-2026-10-31-50-papers-technology-map.md
original:
  - ../../sources/papers/physical-words-latent-reasoning-manipulation_arxiv_2610_26854.md
sources:
  - ../../sources/sites/physword.md
  - ../../sources/papers/physical-words-latent-reasoning-manipulation_arxiv_2610_26854.md
  - ../../sources/blogs/wechat_senlanke_weekly_manipulation_2026-10-19_23.md
  - ../../sources/blogs/wechat_embodied_station_50_papers_scenerig_photo_to_sim_2026-10-31.md
summary: "PhysWord：物理词汇：用于组织机器人操作潜在推理的词汇体系（arXiv:2610.26854）：提出 PhysWord，以原子动作词汇作为语义锚点，将动作词的隐藏状态与未来观测提取的潜在表示对齐。模型自回归预测未来的 Physical Words，并通过视觉或触觉条件表达不同操作阶段的状态变化。"
---

# Physical Words: A Vocabulary for Structuring Latent Reasoning in Robot Manipulation | 用物理词组织机器人操作的潜在推理

本文按 [arXiv v1](https://arxiv.org/abs/2610.26854v1) 正文与附录核对。截图标题所指论文于 2026-10-19 提交。

## 一句话定义

PhysWord 用 16 个原子动作词锚定上下文隐藏状态，让这些状态预测未来视觉或触觉变化，再据此生成连续动作。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLA | Vision-Language-Action | 视觉–语言–动作模型 |
| IL | Imitation Learning | 模仿学习 |
| MoT | Mixture of Transformers | 连接感知、推理与动作分支的架构 |

## 为什么重要

词给出当前要完成哪类动作，隐藏状态保留接触、几何和时序细节。两者配对，既不像纯文字计划那样丢掉物理变化，也不把相同操作完全埋进不可命名的潜变量。

## 流程总览

```mermaid
flowchart TD
  IN["输入：语言指令 + 多视角图像历史 + 可选触觉（T3 encoder）"] --> TP["时序感知分支 Temporal perception branch<br/>Cosmos 初始化，预测未来 H 帧视频潜变量"]
  IN --> RA["推理与动作分支 Reasoning-and-action branch<br/>Qwen3-VL-2B 初始化"]
  TP <-->|"Shared attention：token 级 QKV 拼接"| RA
  RA --> PW["自回归生成 Physical Words<br/>每 s 步一块，共 K=H/s 块，左右末端分别生成 _v / _t 变体"]
  PW --> ACT["Noisy action tokens 关注全部前序上下文<br/>flow-matching 去噪得到 action chunk"]
  GT["训练监督：16 个动作词 + 未来视觉/触觉潜变量目标"] -.-> L["Lvideo + LCE + Llatent 余弦 + Lact"]
  L -.-> PW
```

图依据：论文 §3.2 / §3.3 / §3.4 / §3.5 与 Fig. 2。

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2610.26854](https://arxiv.org/abs/2610.26854) · [PDF](https://arxiv.org/pdf/2610.26854) |
| **作者（arXiv）** | Jiaming Liu, Xinghao Zhu, Yiming Zhang, Shanghang Zhang, Yinxi Wang, Yichu Yang, Zhuoyang Liu, Dantong Niu, Soha Pouya, Juekun Li, Yan Chang |
| **机构** | 英伟达（NVIDIA）、北京大学、加州大学伯克利分校 |
| **arXiv 评论栏** | （无） |
| **开源** | 项目页标注代码即将发布；截至 2026-12-05 未列代码、数据或权重下载链接。 |
| **预训练数据** | 附录 A 表 3 合计 7,400+ 小时，包含人手、DROID、OpenNeoData 和 Sharpa 数据；不是全部带触觉。 |

视觉、触觉使用同一动作标签的不同 token 变体。训练时标签交叉熵保留动作语义，隐藏状态与对应未来感知 latent 做余弦对齐；未来真值只在训练中作监督。推理时从当前及历史观测开始，按块自回归生成词，再用 flow matching 解码动作。纯视觉任务不生成触觉词。

## 源码运行时序图

项目页显示代码待发，无法据源码绘制运行时序。上图是依据论文 §3 的模型结构图。

## 评测与对比

| 结果 | 作者报告 | 适用边界 |
|---|---|---|
| UniVTAC / LIBERO-Long | 90.3% / 99.6% | 仿真；前者 8 个任务分别训练，后者 10 个任务联合训练。两者每任务 50 条训练示范，评估每任务 3 轮 × 100 回合。 |
| 真机，表 2(a) | 四任务平均 71.7%，π0.5 45.8%，FTP-1 55.0% | 包括夹爪和灵巧手；不同基线触觉输入不同，不是同传感器条件下的纯算法比较。 |
| 真机未见配置，表 2(b) | 两任务平均 63.3% | 新背景、物体或位置，不代表未见任务或跨本体泛化。 |
| 预测触觉反馈，表 10 | 无在线触觉的捡纸／插羽毛球为 90.0%／56.7%，实测触觉输入为 93.3%／60.0% | 同一触觉训练检查点，使用训练示范起始帧初始化；不是从未使用过触觉数据。 |

## 工程实践

按当前感知、预测 latent 和动作执行分别记录时间戳；只在目标时刻回馈对应预测。做触觉退化验收时应分别比对实测触觉、潜变量反馈及完全不使用触觉训练的模型，不混用结果。附录 F 的单 H100、batch=1 中位推理延迟 94.6 ms（优化前 205.4 ms）是推理管线，不等于传感器到电机的闭环延迟。

## 局限与风险

当前词汇不覆盖爬楼梯等全身控制；两项触觉反馈试验不能推广为所有工具操作都不需要在线触觉。官方项目页仍显示代码待发，未找到专属代码、权重或完整训练语料的公开下载入口。本次未运行仿真或真机。

## 结论

PhysWord 的可复用对象是带物理上下文的动作语义，不是固定动作轨迹。论文最有说服力的对照在操作阶段切换和触觉反馈，而不是把两个仿真平均分直接当成真机部署上限。

## 关联页面

- [senlanke-weekly-2026-10-19-23-manipulation-technology-map](../overview/senlanke-weekly-2026-10-19-23-manipulation-technology-map.md)
- [manipulation](../tasks/manipulation.md)
- [vla](../methods/vla.md)

## 参考来源

- [PhysWord 项目主页归档](../../sources/sites/physword.md)

- [physical-words-latent-reasoning-manipulation_arxiv_2610_26854.md](../../sources/papers/physical-words-latent-reasoning-manipulation_arxiv_2610_26854.md)
- [wechat_senlanke_weekly_manipulation_2026-10-19_23.md](../../sources/blogs/wechat_senlanke_weekly_manipulation_2026-10-19_23.md)
- [arXiv:2610.26854](https://arxiv.org/abs/2610.26854)
- [arXiv v1 PDF](https://arxiv.org/pdf/2610.26854v1)：正文与附录 A–G。

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2610.26854)
