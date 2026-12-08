---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm, open-source, china-embodied-opensource]
status: complete
updated: 2026-12-07
arxiv: "2607.13960"
venue: "arXiv 2026"
code: https://github.com/open-gigaai/giga-world-policy
summary: "Faster and stronger WAM with a mixture-of-experts transformer architecture, achieving 85ms inference latency on RTX 4090."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
  - ../overview/china-domestic-embodied-opensource-76-companies-technology-map.md
  - ../queries/china-domestic-opensource-424-coverage.md
sources:
  - ../../sources/papers/sun_awesome_wm_2607_13960_gigaworld-policy-0-5-a-faster-and-strong.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
  - ../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md
  - ../../sources/repos/giga-world-policy.md
original:
  - ../../sources/papers/sun_awesome_wm_2607_13960_gigaworld-policy-0-5-a-faster-and-strong.md
---

# GigaWorld-Policy-0.5

**GigaWorld-Policy-0.5: A Faster and Stronger WAM Empowered by AutoResearch** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 195/571** 篇，分组 **62 Joint WAM & Unified VLA-World Models**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Faster and stronger WAM with a mixture-of-experts transformer architecture, achieving 85ms inference latency on RTX 4090.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Faster and stronger WAM with a mixture-of-experts transformer architecture, achieving 85ms inference latency on RTX 4090.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
  OBS["左 / 前 / 右三视角图像<br/>拼成复合观测 o_comp"] --> VAE["Wan 视觉 VAE 编码<br/>视觉潜变量 token"]
  ST["本体状态 s_t / 动作块"] --> MLP["MLP 映射<br/>状态 token / 动作 token"]
  LANG["语言指令"] --> T5["umT5 文本嵌入"]
  subgraph MOT["Mixture-of-Transformers 因果 DiT 块"]
    VE["Visual Expert<br/>当前与未来视觉 token，GigaWorld-1 初始化"]
    AE["Action Expert<br/>动作 token 去噪，由视觉专家权重截取初始化"]
    VE <-->|"多模态自注意力 + 动作中心因果掩码<br/>未来视觉可看动作，动作不可看未来视觉"| AE
  end
  VAE --> VE
  MLP --> AE
  T5 --> VE
  T5 --> AE
  VE -.->|"仅训练：未来视觉预测作为稠密监督"| FV["未来视觉观测"]
  AE --> ACT["动作块<br/>推理时仅解码动作（跳过未来视觉 token）"]
  subgraph TRN["训练流程"]
    P0["GigaWorld-1 视觉专家初始化"] --> P1["机器人数据预训练<br/>AC-WM + WAM 混合训练"] --> P2["目标机器人后训练<br/>动作 + 未来视觉联合优化"]
  end
```

图依据：论文 §3.1–§3.3 / Fig.2。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 195/571 |
| 分组 | 62 Joint WAM & Unified VLA-World Models |
| 出处 | arXiv 2026 |
| 论文 | <https://arxiv.org/abs/2607.13960> |
| 代码/项目 | <https://github.com/open-gigaai/giga-world-policy> |

## 核心机制（归纳）

### 策展导读要点

Faster and stronger WAM with a mixture-of-experts transformer architecture, achieving 85ms inference latency on RTX 4090.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2607.13960) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **62 Joint WAM & Unified VLA-World Models** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「GigaWorld-Policy-0.5」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **62 Joint WAM & Unified VLA-World Models**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant U as 推理调用者
  participant I as inference.py
  participant P as GWPPolicy
  participant M as 条件编码与流模型
  participant O as 动作文件
  U->>I: 输入观测、提示和模型权重
  I->>P: 构造策略并调用 predict
  P->>M: 校验并编码条件后计算动作
  M->>P: 返回预测动作
  I->>O: 导出动作
```

图覆盖 GigaWorld-Policy-0.5 的本地预测样例。输入数组的状态与动作掩码随输入一起验证。

> 核对依据（2026-12-07）：[`open-gigaai/giga-world-policy@f62a8e44`](https://github.com/open-gigaai/giga-world-policy/tree/f62a8e44275e69cca7900a51cb510d07bd0dc63b) 的 [`scripts/inference.sh`](https://github.com/open-gigaai/giga-world-policy/blob/f62a8e44275e69cca7900a51cb510d07bd0dc63b/scripts/inference.sh)、[`scripts/inference.py`](https://github.com/open-gigaai/giga-world-policy/blob/f62a8e44275e69cca7900a51cb510d07bd0dc63b/scripts/inference.py)。

## 常见误区

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

### 原文核对

Table 4 中 RTX 4090 的 110 ms 来自默认推理路径，85 ms 对应 C++ 部署。PiPER 实机的分阶段取放得分为 0.85，两项列出的长程任务均为 0.80，二者采用不同成功判据。

超参数搜索以取水果的验证动作 MSE 选型。正文称报告三项长程任务，Table 3 列出加热与摆餐具两项，本页按表中两项解读。

## 工程实践

先检查图像、状态与掩码格式。记录权重版本、随机种子和延迟测量条件。

## 局限

机器人之间的状态维度和掩码语义可能不同，更换硬件时需要额外核对。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)
- [国内具身开源全景（76 家 · 424 项）](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md) — 本页为该清单对应条目的 站内对应条目页
- [424 项覆盖索引](../queries/china-domestic-opensource-424-coverage.md) — 同公司其它开源入口

## 参考来源

- [`sources/papers/sun_awesome_wm_2607_13960_gigaworld-policy-0-5-a-faster-and-strong.md`](../../sources/papers/sun_awesome_wm_2607_13960_gigaworld-policy-0-5-a-faster-and-strong.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2607.13960>
- [GigaWorld-Policy 源码归档](../../sources/repos/giga-world-policy.md)（<https://github.com/open-gigaai/giga-world-policy>）
- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)
- [arXiv PDF](https://arxiv.org/pdf/2607.13960)：已通读方法部分（实验与附录以略读为准）：§1 Introduction、§3.1 总览、§3.2 模型架构、§3.3 训练流程、§3.4 推理加速，略读 §4 实验设定与 AutoResearch 超参搜索

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2607.13960)
