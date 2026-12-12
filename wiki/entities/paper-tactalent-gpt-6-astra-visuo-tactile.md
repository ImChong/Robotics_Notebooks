---
type: entity
project_id: tactalent-gpt-6-astra-visuo-tactile
tags:
  - paper
  - tactile
  - manipulation
status: complete
updated: 2026-12-12
arxiv: "2610.26846"
project: https://tactalent.github.io/
code: https://github.com/ccyydd/TacTalent
related:
  - ../methods/robotic-manipulation-systems.md
  - ../concepts/tactile-sensing.md
  - ../concepts/contact-rich-manipulation.md
  - ../tasks/manipulation.md
  - ../overview/embodied-station-2026-10-31-50-papers-technology-map.md
original: ../../sources/papers/tactalent_gpt_6_astra_visuo_tactile_arxiv_2610_26846.md
sources:
  - ../../sources/papers/tactalent_gpt_6_astra_visuo_tactile_arxiv_2610_26846.md
  - ../../sources/repos/tactalent_gpt_6_astra_visuo_tactile.md
  - ../../sources/sites/tactalent-gpt-6-astra-visuo-tactile.md
  - ../../sources/blogs/wechat_embodied_station_50_papers_scenerig_photo_to_sim_2026-10-31.md
summary: "GPT-6 Astra Visuo-Tactile Policy（arXiv:2610.26846）：TacTalent以视觉接口输入触觉RGB图像，用少量示范驱动闭环操作；两套仿真基准显示接触信息价值，采样规模、推理成本与真机验证需一起看。"
---

# GPT-6 Astra Visuo-Tactile Policy（arXiv:2610.26846）

**GPT-6 Astra Visuo-Tactile Policy**（*GPT-6 Astra Is a Native Visuo-Tactile Policy for Contact-Rich Manipulation*，[arXiv:2610.26846](https://arxiv.org/abs/2610.26846)，[项目页](https://tactalent.github.io/)，[代码](https://github.com/ccyydd/TacTalent)）来自 [具身智能小站 2026-10-31 盘点](../../sources/blogs/wechat_embodied_station_50_papers_scenerig_photo_to_sim_2026-10-31.md)，属「触觉与精细操作」组。

## 一句话定义

**TacTalent以视觉接口输入触觉RGB图像，用少量示范驱动闭环操作；两套仿真基准显示接触信息价值，采样规模、推理成本与真机验证需一起看。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| GPT-6 Astra Visuo-Tactile Policy | GPT-6 Astra Is a Native Visuo-Tactile Policy for Contact-Rich Manipulation | 本文方法 / 基准的简称 |

## 为什么重要

- 把触觉图像直接交给通用模型。
- 开源结论：**已开源**（步骤 2.5，2026-10-31）。仓库可达（git ls-remote）。项目页 HTTP 200。
- 同期同组工作见 [单图重建仿真、VLA 适配评测与跨形态世界模型：具身智能小站 10-31 期 50 篇阅读坐标](../overview/embodied-station-2026-10-31-50-papers-technology-map.md)。

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2610.26846](https://arxiv.org/abs/2610.26846) |
| **开源** | **已开源** |
| **要点** | TacTalent以视觉接口输入触觉RGB图像，用少量示范驱动闭环操作；两套仿真基准显示接触信息价值，采样规模、推理成本与真机验证需一起看。 |
| **文内指标** | 公众号未给具体数字，本页不引用。 |

## 源码运行时序图

固定 [`75441c18`](https://github.com/ccyydd/TacTalent/tree/75441c18c3054b6032c4923f4047b9deaef26694)，静态核对 README、`scripts/evaluate.sh` 与 CLI 分发（评估仓库，不含本地模型权重）；未运行仿真、模型或真机。

```mermaid
sequenceDiagram
participant U as 操作者
  participant S as scripts/evaluate.sh
  participant C as tactalent eval
  participant B as 参考目录与评估配置
  participant O as 评估输出路径
  U->>S: 指定基准与评估计划
  S->>C: 设置 Python 路径并启动评估命令
  C->>B: 读取采样、输入模态与示范引用
  alt 只生成执行计划
    C-->>U: 返回选取的回合，不运行仿真或模型
  else 执行评估
    C->>O: 保存成功结果、动作、执行记录与视频
  end
```

## 实验与评测

- 公众号未给具体数字，本页不引用。
- **读法：** 本页为索引级摘要，依据公众号转述的官方摘要与仓库信息整理；逐项数字与 baseline 以原文 PDF 为准。

## 与其他工作对比

表 4 完整 API 响应中位数为视觉 15.4 s 与视觉加触觉 14.0 s（P90 46.3 s 与 44.0 s）。只含去重且正输出 token 的有效响应，排除模拟执行，每次响应可发多个动作。

- 横向索引见 [单图重建仿真、VLA 适配评测与跨形态世界模型：具身智能小站 10-31 期 50 篇阅读坐标](../overview/embodied-station-2026-10-31-50-papers-technology-map.md)；同 arXiv 不重复造页。

## 结论

**把触觉图像直接交给通用模型：TacTalent以视觉接口输入触觉RGB图像，用少量示范驱动闭环操作；两套仿真基准显示接触信息价值，采样规模、推理成本与真机验证需一起看。**

1. 开源边界：**已开源** — 仓库可达（git ls-remote）。项目页 HTTP 200。
2. 核心机制：TacTalent以视觉接口输入触觉RGB图像，用少量示范驱动闭环操作；两套仿真基准显示接触信息价值，采样规模、推理成本与真机验证需一起看。
3. 复现与选型前核对任务协议、硬件与基准口径，勿直接横比公众号摘录数字。

## 工程实践

报告费用时按表 3 把缓存输入、重试与工具链时延分列；把动作决策次数从端到端模拟步数中拆开。

## 局限与风险

不同输入阶段的请求构成与服务条件不同，观察到的中位差不证明触觉会降低推理时延；也不是硬件实时伺服的证据。

## 关联页面

- [模仿学习](../methods/imitation-learning.md) — 延伸阅读，理解示范数据如何用于策略训练。
- [tactile-sensing](../concepts/tactile-sensing.md)
- [contact-rich-manipulation](../concepts/contact-rich-manipulation.md)
- [manipulation](../tasks/manipulation.md)
- [embodied-station-2026-10-31-50-papers-technology-map](../overview/embodied-station-2026-10-31-50-papers-technology-map.md)

## 参考来源

- [tactalent_gpt_6_astra_visuo_tactile_arxiv_2610_26846.md](../../sources/papers/tactalent_gpt_6_astra_visuo_tactile_arxiv_2610_26846.md)
- [wechat_embodied_station_50_papers_scenerig_photo_to_sim_2026-10-31.md](../../sources/blogs/wechat_embodied_station_50_papers_scenerig_photo_to_sim_2026-10-31.md)
- [arXiv:2610.26846](https://arxiv.org/abs/2610.26846)

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2610.26846)
- [项目页](https://tactalent.github.io/)
- [https://github.com/ccyydd/TacTalent](https://github.com/ccyydd/TacTalent)
