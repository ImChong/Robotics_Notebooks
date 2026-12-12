---
type: entity
project_id: robojev
tags:
  - paper
  - benchmark
  - evaluation
status: complete
updated: 2026-12-12
arxiv: "2610.33718"
project: https://huggingface.co/josefchen/RoboJev-27B
related:
  - ../queries/embodied-eval-benchmark-selection-loop.md
  - ../concepts/simulation-evaluation-infrastructure.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
  - ../overview/embodied-station-2026-10-28-59-papers-technology-map.md
original: ../../sources/papers/last500-20261212-539.md
sources:
  - ../../sources/papers/last500-20261212-539.md
  - ../../sources/papers/robojev_arxiv_2610_33718.md
  - ../../sources/sites/robojev.md
  - ../../sources/blogs/wechat_embodied_station_59_papers_human_video_to_robot_experience_2026-10-28.md
summary: "RoboJev（arXiv:2610.33718）：以任务指令、操作视频抽帧和可选辅助视角判断执行成功，用低秩适配训练视觉语言裁判。"
---

# RoboJev（arXiv:2610.33718）

**RoboJev**（*RoboJev: An Open Vision-Language Judge for Robot Success Detection*，[arXiv:2610.33718](https://arxiv.org/abs/2610.33718)，[项目页](https://huggingface.co/josefchen/RoboJev-27B)）来自 [具身智能小站 2026-10-28 盘点](../../sources/blogs/wechat_embodied_station_59_papers_human_video_to_robot_experience_2026-10-28.md)，属「评测与基准」组。

## 一句话定义

**以任务指令、操作视频抽帧和可选辅助视角判断执行成功，用低秩适配训练视觉语言裁判。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RoboJev | RoboJev: An Open Vision-Language Judge for Robot Success Detection | 本文方法 / 基准的简称 |

## 为什么重要

- 判断机器人是否完成任务。提供成功检测研究入口，使用时仍需确认新场景的标签定义、失败类型与泛化。
- 开源结论：**已开源**（步骤 2.5，2026-10-28）。公众号只给 Hugging Face 模型页；页面链接的 GitHub 仓库 josefchen/robojev 经 git ls-remote 可达。
- 同期同组工作见 [潜在动作、免渲染事件仿真与机器人评测：具身智能小站 10-28 期 59 篇阅读坐标](../overview/embodied-station-2026-10-28-59-papers-technology-map.md)。

## 流程总览

```mermaid
flowchart TD
    A["任务指令 u"] --> P["Prompt：指令 + 时间顺序 + 其他视角说明"]
    B["主相机视频 V：均匀抽 K=10 帧"] --> P
    C["各辅助相机最后一帧"] --> P
    P --> M["JEV-27B-VL 视觉语言模型<br/>冻结视觉编码器与 merger + 语言模型 LoRA rank 32"]
    M --> Z["答案位 false / true 两个 token 的 logits"]
    Z --> R["校准读出：加偏置 b，温度 T=0.9 softmax"]
    R --> O["P(success)：episode 结束时是否完成任务"]
    subgraph TR["仅训练阶段"]
        D["52,598 条 episode：RBM-1M、ArmnetBench、社区、ViFailback、DROID"] --> L["加权二元交叉熵"]
        T["基座 JEV 教师（LoRA 关闭，无梯度）"] --> K["KL(base ∥ adapted)，仅研究数据源，λ=1"]
        L --> U["更新 LoRA"]
        K --> U
    end
    U -.-> M
```

图依据：论文 §3.1 / §3.2 / §3.3 / Fig.2

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2610.33718](https://arxiv.org/abs/2610.33718) |
| **开源** | **已开源** |
| **要点** | 以任务指令、操作视频抽帧和可选辅助视角判断执行成功，用低秩适配训练视觉语言裁判。 |
| **文内指标** | 公众号转述：提供成功检测研究入口，使用时仍需确认新场景的标签定义、失败类型与泛化。 |

## 源码运行时序图

**不适用（已开源）** — 公众号只给 Hugging Face 模型页；页面链接的 GitHub 仓库 josefchen/robojev 经 git ls-remote 可达。 不编造运行脚本；代码公开后再补。

## 实验与评测

- 公众号转述：提供成功检测研究入口，使用时仍需确认新场景的标签定义、失败类型与泛化。
- **读法：** 入库线索来自策展；本轮已按固定版本原文复核关键实验与边界。本页只摘记关键口径，完整比较见原文各表。

## 与其他工作对比

- 横向索引见 [潜在动作、免渲染事件仿真与机器人评测：具身智能小站 10-28 期 59 篇阅读坐标](../overview/embodied-station-2026-10-28-59-papers-technology-map.md)；同 arXiv 不重复造页。

## 结论

**判断机器人是否完成任务：提供成功检测研究入口，使用时仍需确认新场景的标签定义、失败类型与泛化。**

1. 开源边界：**已开源** — 公众号只给 Hugging Face 模型页；页面链接的 GitHub 仓库 josefchen/robojev 经 git ls-remote 可达。
2. 核心机制：以任务指令、操作视频抽帧和可选辅助视角判断执行成功，用低秩适配训练视觉语言裁判。
3. 复现与选型前核对任务协议、硬件与基准口径，勿直接横比公众号摘录数字。

## 关联页面

- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md) — 本页可归入其 ③ 策略任务成功率评测层：以 LoRA 微调的 VLM 裁判自动判执行成功
- [simulation-evaluation-infrastructure](../concepts/simulation-evaluation-infrastructure.md)
- [vla](../methods/vla.md)
- [manipulation](../tasks/manipulation.md)
- [embodied-station-2026-10-28-59-papers-technology-map](../overview/embodied-station-2026-10-28-59-papers-technology-map.md)

## 参考来源

- [固定一手资料核对](../../sources/papers/last500-20261212-539.md)

- [robojev_arxiv_2610_33718.md](../../sources/papers/robojev_arxiv_2610_33718.md)
- [wechat_embodied_station_59_papers_human_video_to_robot_experience_2026-10-28.md](../../sources/blogs/wechat_embodied_station_59_papers_human_video_to_robot_experience_2026-10-28.md)
- [arXiv:2610.33718](https://arxiv.org/abs/2610.33718)
- [arXiv PDF](https://arxiv.org/pdf/2610.33718)：已通读方法部分（实验与附录以略读为准）：§3.1 输入与读出、§3.2 训练数据、§3.3 适配与校准、Fig.2

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2610.33718)
- [项目页](https://huggingface.co/josefchen/RoboJev-27B)


## 原文边界核对

表 1 按不同数据源列裁判测试，原文特别注明各源 held-out 语义不同；评价采用有明确成功/失败标注的回合。

裁判能识别已标注终态不代表自动奖励适合在线优化，模糊回合与域差异需要另测。

## 工程实践

裁判能识别已标注终态不代表自动奖励适合在线优化，模糊回合与域差异需要另测。


## 局限与风险

裁判能识别已标注终态不代表自动奖励适合在线优化，模糊回合与域差异需要另测。
