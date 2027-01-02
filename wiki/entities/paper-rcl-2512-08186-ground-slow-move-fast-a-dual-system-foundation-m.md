---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2027-01-02
arxiv: "2512.08186"
venue: "ICLR 2026"
summary: "RCL Awesome WAM 清单收录（VLA）；细节以原文 PDF / 项目页为准。"
related:
  - paper-rcl-wam-robot-learning-control-survey.md
  - ../overview/rcl-awesome-wam-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/rcl_awesome_wam_2512_08186_ground-slow-move-fast-a-dual-system-foun.md
  - ../../sources/papers/rcl_awesome_wam_catalog.md
  - ../../sources/repos/awesome-world-action-models-rcl.md
  - ../../sources/repos/internrobotics-internnav.md
  - ../../sources/papers/rcl-2512-08186-ground-slow-move-fast-a-dual-system-foundation-m_arxiv_2512_08186.md
original:
  - ../../sources/papers/rcl-2512-08186-ground-slow-move-fast-a-dual-system-foundation-m_arxiv_2512_08186.md
authors:
  - "Meng Wei"
  - "Chenyang Wan"
  - "Jiaqi Peng"
  - "Xiqian Yu"
  - "Yuqiang Yang"
  - "Delin Feng"
  - "Wenzhe Cai"
  - "Chenming Zhu"
  - "Tai Wang"
  - "Jiangmiao Pang"
  - "Xihui Liu"
institutions: [shanghai-ai-lab, hku, zju, tsinghua]
---

# Ground Slow, Move Fast

**Ground Slow, Move Fast: A Dual-System Foundation Model for Generalizable Vision-and-Language Navigation** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 237/564** 篇，分组 **VLA**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2512.08186v1 作者元数据](https://arxiv.org/abs/2512.08186v1)，论文标题与本节点或对应原文归档一致；[同版本原文署名区](https://arxiv.org/html/2512.08186v1) 中明确匹配的已注册机构：Shanghai AI Laboratory、University of Hong Kong、Zhejiang University、Tsinghua University。仅计可从明确署名字段归一的机构，未核实全部单位或逐作者关系，不根据邮箱、资助、产品名推断。

## 一句话定义

RCL Awesome WAM 清单收录（VLA）；细节以原文 PDF / 项目页为准。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- RCL Awesome WAM 清单收录（VLA）；细节以原文 PDF / 项目页为准。
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart LR
  I["语言指令 + 历史 / 当前 RGB"] --> S2
  subgraph S2["System 2（慢，约 2 Hz）：Qwen-VL-2.5 7B"]
    D{"视角是否足够？"}
    D -->|否| V["View Adjust：Turn Left/Right 15°、Look Up/Down 15°"]
    V --> D
    D -->|是| P["Pixel Goal：图像内下一航点 2D 坐标"]
    P --> Q["追加 latent queries Z，经 VLM 得 Z'"]
  end
  Q -->|"异步 latent goal Z'"| S1
  R["高频当前 RGB（t+k）+ System 2 时刻末帧（t）"] --> E["ViT 编码 + Self-Attention 融合 + Q-Former 压缩为 32 token"]
  E --> S1
  subgraph S1["System 1（快，约 30 Hz）：Diffusion Transformer"]
    T["Flow Matching 生成 32 个稠密航点轨迹"]
  end
  S1 --> C["低层控制器跟随轨迹"]
```

图依据：论文 §3 / Fig.2（System 2 §3.1、System 1 §3.2；2 Hz / 30 Hz / 200 Hz 频率来自 Fig.1 示意）

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 237/564 |
| 分组 | VLA |
| 出处 | ICLR 2026 |
| 论文 | <https://arxiv.org/abs/2512.08186> |
| 子类 / 象限 | 分层与双系统VLA · 不适用 |

## 核心机制（归纳）

### 策展导读要点

RCL Awesome WAM 清单收录（VLA）；细节以原文 PDF / 项目页为准。

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2512.08186) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **VLA** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Ground Slow, Move Fast」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **VLA**，以及 Contribution 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 原文核对

表 3 的 R2R 未见场景成功率从标准任务 64.3% 降到 Social-VLN 的 37.2%，动态行人碰撞率为 35.4%。附录 A 的第二阶段冻结 QwenVL，仅训练四个轨迹查询及扩散策略，生成 32 个定间隔轨迹点。

[2512.08186v1 PDF](https://arxiv.org/pdf/2512.08186v1) 的§§3–6，表 1–3 与跨本体实验。DualVLN 的慢系统按语言和视觉定位中期像素目标，快扩散策略由显式目标和隐式条件共同指导短期局部轨迹。Social-VLN 另测有动态人的环境。详见[原文归档](../../sources/papers/rcl-2512-08186-ground-slow-move-fast-a-dual-system-foundation-m_arxiv_2512_08186.md)。

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant U as 导航调用方
  participant A as InternVLAN1Agent
  participant S as System 2 worker
  participant F as System 1
  U->>A: 传入观察与导航指令
  A->>S: 根据刷新条件安排慢推理
  S->>A: 返回像素目标或潜条件
  A->>F: 结合实时观测与缓存条件预测
  F->>A: 返回短时轨迹
  A->>U: 返回本步动作
```

图覆盖公开代理的异步双系统推理。不同本体仍需适配底层轨迹执行。

> 核对依据（2026-12-08）：[`InternRobotics/InternNav@7a5c6240`](https://github.com/InternRobotics/InternNav/tree/7a5c62400ac45b313d9b709c740b64191556a242) 的 [`internnav/agent/internvla_n1_agent.py`](https://github.com/InternRobotics/InternNav/blob/7a5c62400ac45b313d9b709c740b64191556a242/internnav/agent/internvla_n1_agent.py)、[`internnav/agent/internvla_n1_agent_realworld.py`](https://github.com/InternRobotics/InternNav/blob/7a5c62400ac45b313d9b709c740b64191556a242/internnav/agent/internvla_n1_agent_realworld.py)。

## 工程实践

评测应区分 VLN-CE、物理本体控制与 Social-VLN。记录慢系统更新频率与紧急避障。

## 常见误区与局限

1. 不要把 Awesome 条目的 Contribution 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- [相关纵深路线](../../roadmap/depth-navigation.md)
- 列表实体：[Awesome World-Action Models（RCL）](paper-rcl-wam-robot-learning-control-survey.md)
- 技术地图：[RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [原文归档](../../sources/papers/rcl-2512-08186-ground-slow-move-fast-a-dual-system-foundation-m_arxiv_2512_08186.md)
- [官方实现及版本](../../sources/repos/internrobotics-internnav.md)
- [`sources/papers/rcl_awesome_wam_2512_08186_ground-slow-move-fast-a-dual-system-foun.md`](../../sources/papers/rcl_awesome_wam_2512_08186_ground-slow-move-fast-a-dual-system-foun.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://arxiv.org/abs/2512.08186>
- [arXiv PDF](https://arxiv.org/pdf/2512.08186)：已通读方法部分（实验与附录以略读为准）：§3 Method（3.1 System 2、3.2 System 1、3.3 实现细节）

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://arxiv.org/abs/2512.08186)

## Awesome Agentic Robots 导航补充

- **论文入口：** [arXiv:2512.08186](https://arxiv.org/abs/2512.08186)。
- **项目或官方发布入口：** [官方代码或发布入口](https://github.com/InternRobotics/InternNav)。
- **清单记录：** `survey_ax_2512_08186`；本次仅补充身份与链接，未重新通读或核验已有结论。
