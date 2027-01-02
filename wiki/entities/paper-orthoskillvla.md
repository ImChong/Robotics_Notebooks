---
type: entity
tags: [paper, vla, continual-learning, moe, skill-adaptation]
status: complete
updated: 2027-01-02
arxiv: "2608.19589"
code: https://github.com/Jiaqi-Wangx/OrthoSkillVLA
related:
  - ../methods/vla.md
  - ../tasks/manipulation.md
  - ../entities/libero-benchmark.md
  - ./paper-atomicvla.md
  - ../overview/video-contact-control-10-papers-technology-map.md
sources:
  - ../../sources/papers/orthoskillvla_arxiv_2608_19589.md
  - ../../sources/repos/orthoskillvla.md
  - ../../sources/blogs/wechat_embodied_station_video_contact_control_10_papers_2026-08-22.md
summary: "OrthoSkillVLA（arXiv:2608.19589，PRCV 2026）：VLM/ActionHead 分组件正交子空间 + 轻量 MoE 输出层；缓解 VLA 连续学技能遗忘；GitHub 已开源。"
original:
  - ../../sources/papers/next500-20261212-rank-303.md
authors:
  - "Jiaqi Wang"
  - "Zhou Fang"
  - "Qiongfeng Shi"
  - "Yi Zhou"
---

# OrthoSkillVLA

**OrthoSkillVLA: Continual Skill Learning via Gradient-Informed Skill Subspace Adaptation**（[arXiv:2608.19589](https://arxiv.org/abs/2608.19589)，[代码](https://github.com/Jiaqi-Wangx/OrthoSkillVLA)）——（见论文；PRCV 2026）。

> 署名核对（2027-01-02）：[arXiv:2608.19589v1 作者元数据](https://arxiv.org/abs/2608.19589v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

**VLA 持续学习的难点是不同模块遗忘方式不同——不能对整个模型套同一约束。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLA | Vision-Language-Action | 视觉-语言-动作模型 |
| MoE | Mixture of Experts | 多专家混合解码 |
| X-VLA | Cross-embodiment VLA | 本文基座预训练模型 |

## 关联页面

[机器人操作](../tasks/manipulation.md)：对照具身策略输入、动作执行和任务指标。

## 核心原理

表 1 在基准比较持续学习指标，表 2 用实际机器人阶段性学习的 20 次试验；模块预算与专家解码另外单独消融。

## 工程实践

同一阶段记录旧技能保持与新技能适应；前向新任务学习不是没有灾难遗忘的证据。

## 局限与风险

同一阶段记录旧技能保持与新技能适应；前向新任务学习不是没有灾难遗忘的证据。

## 为什么重要

- 纳入 [具身智能小站 2026-08-22 十篇盘点](../../sources/blogs/wechat_embodied_station_video_contact_control_10_papers_2026-08-22.md) 的「视频→接触→控制→VLA 持续学习」主线。
- 开源状态（入库日）：**已开源**。

## 核心信息

| 项 | 内容 |
|----|------|
| **机构** | （见论文；PRCV 2026） |
| **出处** | arXiv:2608.19589（2026-08） |
| **开源** | **已开源** |

### 流程总览

```mermaid
flowchart LR
  pre[VLA 预训练] --> ortho[VLM/ActionHead 子空间约束]
  ortho --> moe[技能 MoE 速度解码器]
  moe --> seq[顺序技能微调无 replay]
```

## 评测

| 项 | 内容 |
|----|------|
| **仿真基准** | LIBERO-90 三技能顺序学习（开源训练/评测脚本） |
| **真机** | 论文报仿真与真机双验证 |
| **核心指标口径** | 顺序学新技能后对旧技能的保留（无演示 replay 设定） |
| **消融观察** | VLM 侧易容量耗尽；ActionHead 对扰动更敏感；输出层冻结成瓶颈、全量更新易覆盖旧映射 |

- 数据出处：[ingest 摘录「组件异质 / 结果」](../../sources/papers/orthoskillvla_arxiv_2608_19589.md)。
- **本页未列定量指标**：摘录仅给出「更好保留旧技能」的定性结论；[开源仓 `Jiaqi-Wangx/OrthoSkillVLA`](https://github.com/Jiaqi-Wangx/OrthoSkillVLA) 含 LIBERO 连续技能训练与仿真评测，可单卡复现核对（多卡训练未支持）。

## 结论

**组件级正交子空间 + 轻量 MoE 能在无演示 replay 下更好保留旧技能。**

- VLM 易受容量耗尽；ActionHead 对扰动更敏感
- 输出层冻结成瓶颈、全量更新易覆盖旧映射
- LIBERO-90 三技能顺序学习开源脚本
- 单卡复现；多卡训练未支持

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    actor Dev as 开发者
    participant Sh as train_orthoskillvla.sh
    participant Tr as OrthoSkillVLA 训练
    participant Dep as scripts/deploy.py
    participant Ev as libero_client-skills.py
    Dev->>Sh: 指定技能顺序 (otp/pot/opt)
    Sh->>Tr: 顺序技能 + 子空间/MoE 更新
    Tr-->>Dev: 每技能 model/ + subspace.pt
    Dev->>Dep: 加载末技能 merged X-VLA
    Dep->>Ev: LIBERO 仿真 50 rollout/技能
    Ev-->>Dev: results.json 保留率
```

## 与其他页面的关系

- [vla](../methods/vla.md)
- [manipulation](../tasks/manipulation.md)
- [libero-benchmark](../entities/libero-benchmark.md)
- [AtomicVLA](./paper-atomicvla.md) — SG-MoE 原子技能库 + routing 持续学习对照
- [视频–接触–控制 10 篇技术地图](../overview/video-contact-control-10-papers-technology-map.md)

## 参考来源

- [orthoskillvla_arxiv_2608_19589](../../sources/papers/orthoskillvla_arxiv_2608_19589.md)
- [orthoskillvla](../../sources/repos/orthoskillvla.md)
- [wechat_embodied_station_video_contact_control_10_papers_2026-08-22](../../sources/blogs/wechat_embodied_station_video_contact_control_10_papers_2026-08-22.md)

## 推荐继续阅读

- [arXiv:2608.19589](https://arxiv.org/abs/2608.19589)
- [OrthoSkillVLA 官方代码](https://github.com/Jiaqi-Wangx/OrthoSkillVLA)


## 一手证据核对：表 1–5 与持续学习实验

表 1 在基准比较持续学习指标，表 2 用实际机器人阶段性学习的 20 次试验；模块预算与专家解码另外单独消融。

同一阶段记录旧技能保持与新技能适应；前向新任务学习不是没有灾难遗忘的证据。

- [原文核对归档](../../sources/papers/next500-20261212-rank-303.md)。
