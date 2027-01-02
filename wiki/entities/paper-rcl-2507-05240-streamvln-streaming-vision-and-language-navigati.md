---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2027-01-02
arxiv: "2507.05240"
venue: "2025"
code: https://github.com/InternRobotics/StreamVLN
summary: "RCL Awesome WAM 清单收录（VLA）；细节以原文 PDF / 项目页为准。"
related:
  - paper-rcl-wam-robot-learning-control-survey.md
  - ../overview/rcl-awesome-wam-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/rcl_awesome_wam_2507_05240_streamvln-streaming-vision-and-language.md
  - ../../sources/papers/rcl_awesome_wam_catalog.md
  - ../../sources/repos/awesome-world-action-models-rcl.md
  - ../../sources/repos/internrobotics-streamvln.md
  - ../../sources/papers/rcl-2507-05240-streamvln-streaming-vision-and-language-navigati_arxiv_2507_05240.md
  - ../../sources/sites/streamvln-project.md
original:
  - ../../sources/papers/rcl-2507-05240-streamvln-streaming-vision-and-language-navigati_arxiv_2507_05240.md
authors:
  - "Meng Wei"
  - "Chenyang Wan"
  - "Xiqian Yu"
  - "Tai Wang"
  - "Yuqiang Yang"
  - "Xiaohan Mao"
  - "Chenming Zhu"
  - "Wenzhe Cai"
  - "Hanqing Wang"
  - "Yilun Chen"
  - "Xihui Liu"
  - "Jiangmiao Pang"
institutions: [hku, zju, shanghai-ai-lab, sjtu]
---

# StreamVLN

**StreamVLN: Streaming Vision-and-Language Navigation via SlowFast Context Modeling** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 255/564** 篇，分组 **VLA**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2507.05240v2 作者元数据](https://arxiv.org/abs/2507.05240v2)，论文标题与本节点或对应原文归档一致；[同版本原文署名区](https://arxiv.org/html/2507.05240v2) 中明确匹配的已注册机构：University of Hong Kong、Zhejiang University、Shanghai AI Lab、Shanghai Jiao Tong University。仅计可从明确署名字段归一的机构，未核实全部单位或逐作者关系，不根据邮箱、资助、产品名推断。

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
flowchart TD
    IN["输入：语言指令 + 连续 RGB 视频流<br/>（每个 episode 视为多轮对话 o_i → a_i）"] --> LLM["基于 LLaVA-Video 的 LLM 解码器<br/>交错建模视觉 / 语言 / 动作"]
    subgraph FAST["快速流式对话上下文"]
        SW["滑动窗口 KV cache<br/>保留最近 N 轮对话"]
    end
    subgraph SLOW["慢速更新记忆"]
        FULL["窗口写满：卸载 KV 状态，丢弃提示与动作 token"] --> PRUNE["体素式 3D 空间剪枝（免训练）<br/>深度反投影到共享 3D 体素，同体素仅保留最新 token"]
        PRUNE --> MEM["记忆 token 状态 M_0 … M_j"]
    end
    SW --> LLM
    MEM --> LLM
    LLM --> ACT["逐 token 自回归生成动作 a_i"]
    SW --> FULL
    ACT --> NEXT["下一轮观测 o_(i+1) 追加到 token 流"]
    NEXT --> LLM
    CT["多源联合训练 Co-Training<br/>导航数据（MP3D / HM3D / DAgger）+ 通用多模态数据（VQA / MMC4）"] -.-> LLM
```

图依据：论文 §III-A–D / Fig.2、Fig.3、Algorithm 1

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 255/564 |
| 分组 | VLA |
| 出处 | 2025 |
| 论文 | <https://arxiv.org/abs/2507.05240> |
| 代码/项目 | <https://github.com/InternRobotics/StreamVLN> |
| 子类 / 象限 | 自回归VLA · 记忆与长时序VLA · 不适用 |

## 核心机制（归纳）

### 策展导读要点

RCL Awesome WAM 清单收录（VLA）；细节以原文 PDF / 项目页为准。

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2507.05240) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **VLA** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「StreamVLN」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **VLA**，以及 Contribution 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 原文核对

表 I 的 R2R val-unseen 中 StreamVLN† 为 56.4 SR / 50.2 SPL，仅剪历史记忆时为 57.4 / 51.1。汇报以表内具体配置为准。空间剪枝额外需要深度与里程计，纯 RGB 模型设置要分列。

[2507.05240v2 PDF](https://arxiv.org/pdf/2507.05240v2) 的§§III–V，导航和问答对照及消融。慢上下文和快视觉流在同一推理框架中处理，较长的视觉缓存未必改善长程导航。作者分别给出导航的 SR、SPL 和多模态问答结果。详见[原文归档](../../sources/papers/rcl-2507-05240-streamvln-streaming-vision-and-language-navigati_arxiv_2507_05240.md)。

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant U as 评估 launcher
  participant E as VLNEvaluator
  participant H as Habitat 环境
  participant M as StreamVLNForCausalLM
  U->>E: torchrun 启动并加载权重
  E->>H: 按划分重置 episode
  H->>E: 返回 RGB-D 位姿与指令
  E->>M: 生成下一步动作
  M->>E: 返回动作 token
  E->>H: 解析并 step
  E->>U: 汇总 SR 和 SPL
```

Habitat 多卡评估需要匹配的场景与数据划分。

> 核对依据（2026-12-08）：[`InternRobotics/StreamVLN@e48f6ff7`](https://github.com/InternRobotics/StreamVLN/tree/e48f6ff7e9201d93aae003e8f64b04c00cec13bc) 的 [`scripts/streamvln_eval_multi_gpu.sh`](https://github.com/InternRobotics/StreamVLN/blob/e48f6ff7e9201d93aae003e8f64b04c00cec13bc/scripts/streamvln_eval_multi_gpu.sh)、[`streamvln/streamvln_eval.py`](https://github.com/InternRobotics/StreamVLN/blob/e48f6ff7e9201d93aae003e8f64b04c00cec13bc/streamvln/streamvln_eval.py)、[`streamvln/model/stream_video_vln.py`](https://github.com/InternRobotics/StreamVLN/blob/e48f6ff7e9201d93aae003e8f64b04c00cec13bc/streamvln/model/stream_video_vln.py)。

## 工程实践

固定 Habitat 划分、数据混合与上下文长度。导航延迟需和成功率及路径效率一起报告。

## 常见误区与局限

1. 不要把 Awesome 条目的 Contribution 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- [相关纵深路线](../../roadmap/depth-navigation.md)
- 列表实体：[Awesome World-Action Models（RCL）](paper-rcl-wam-robot-learning-control-survey.md)
- 技术地图：[RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [官方项目页与开放状态](../../sources/sites/streamvln-project.md)

- [原文归档](../../sources/papers/rcl-2507-05240-streamvln-streaming-vision-and-language-navigati_arxiv_2507_05240.md)
- [官方实现及版本](../../sources/repos/internrobotics-streamvln.md)
- [`sources/papers/rcl_awesome_wam_2507_05240_streamvln-streaming-vision-and-language.md`](../../sources/papers/rcl_awesome_wam_2507_05240_streamvln-streaming-vision-and-language.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://arxiv.org/abs/2507.05240>
- [arXiv PDF](https://arxiv.org/pdf/2507.05240)：已通读方法部分（实验与附录以略读为准）：§I 引言、§III 方法（III-A 多轮自回归生成、III-B 快速流式对话上下文、III-C 慢速更新记忆、III-D 联合训练）

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://arxiv.org/abs/2507.05240)
