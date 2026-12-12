---
type: entity
tags:
  - paper
  - bimanual
  - manipulation
status: complete
updated: 2026-11-02
arxiv: "2610.37533"
project_id: which-hand-was-late-bimanual-failure-diagnosis
related:
  - ../overview/senlanke-weekly-2026-10-26-30-manipulation-technology-map.md
  - ../tasks/manipulation.md
  - ../methods/vla.md
sources:
  - ../../sources/papers/which-hand-was-late-bimanual-failure-diagnosis_arxiv_2610_37533.md
  - ../../sources/blogs/wechat_senlanke_weekly_manipulation_2026-10-26_30.md
summary: "Which Hand Was Late：哪只手延迟了？双臂工具使用中的失败诊断与恢复（arXiv:2610.37533）：系统分析不同传感器配置能够识别哪些失败原因，并建立基于诊断结果的恢复策略。实验发现，部分失败原因在被动观测下无法唯一确定，因此恢复策略需要根据可观测性决定直接修正还是进一步获取信息。"
original:
  - ../../sources/papers/last500-20261212-rank-691.md
---

# Which Hand Was Late：哪只手延迟了？双臂工具使用中的失败诊断与恢复

**Which Hand Was Late**（*Which Hand Was Late? Diagnosis for Robot Failure Recovery in Bimanual Tool Use*，[arXiv:2610.37533](https://arxiv.org/abs/2610.37533)）收录于 senlanke「具身运控lab」10-26–10-30 前沿论文动态（Manipulation）。本页依据**周报条目 + arXiv 摘要页**整理，流程图依据论文方法部分（见参考来源），未逐页核对实验数字；指标与结论以论文为准。

## 一句话定义

**Which Hand Was Late：哪只手延迟了？双臂工具使用中的失败诊断与恢复——系统分析不同传感器配置能够识别哪些失败原因，并建立基于诊断结果的恢复策略。实验发现，部分失败原因在被动观测下无法唯一确定，因此恢复策略需要根据可观测性决定直接修正还是进一步获取信息。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLA | Vision-Language-Action | 视觉–语言–动作模型 |
| IL | Imitation Learning | 模仿学习 |

## 工程实践

同世界回放的可识别性不同于未知物理环境的一般错误归因；恢复结果不是任意双臂控制证明。

## 局限与风险

同世界回放的可识别性不同于未知物理环境的一般错误归因；恢复结果不是任意双臂控制证明。

## 为什么重要

- 周报所述待解决的问题：双臂工具操作的失败可能来自左右臂不同步、工具滑移或接触力不足。单一相机或单臂传感器未必能够区分这些原因。

## 流程总览

```mermaid
flowchart TD
  A["仿真双臂锁具任务<br/>双 Franka Panda: 工具手转钥匙 + 推门手"] --> B["脚本控制器每次尝试注入一个故障<br/>隐藏阈值 τ 不进入任何观测"]
  B --> C["记录轨迹 trace<br/>758 次尝试 / 17 扇门"]
  C --> D["按 trace 读出标签<br/>成功 / wrong / timing / force / 双因"]
  C --> E["逐通道探针<br/>L2 逻辑回归, 按门分组 5 折, 门内 AUC"]
  E --> F["哪个传感器能区分哪类失败<br/>工具打滑 / 哪只手晚 / 双因不可辨"]
  D --> G["重放修复: 重新定时 / 加大推力 / 两者并用"]
  F --> H["升级式修复策略<br/>先判是否重叠, 失败则两者并用"]
  G --> H
  C --> I["Qwen3-VL 8B: 前后两帧 + 是/否提问<br/>得分 logP(Yes)-logP(No)"]
  I --> J["对残差流做线性探针<br/>对比答案读出方向 d 与探针方向"]
  D --> J
```

图依据：论文 §3（任务、trace 标签、探针协议）、§4–§6、Fig.1–5

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2610.37533](https://arxiv.org/abs/2610.37533) · [PDF](https://arxiv.org/pdf/2610.37533) |
| **作者（arXiv）** | Bonin, Baptiste, Strickland, Caro, Durand, Audrey |
| **机构（周报所述，未逐条核实）** | 待核实（作者：Baptiste Bonin、Caro Strickland、Audrey Durand）。 |
| **arXiv 评论栏** | （无） |
| **开源** | arXiv 摘要页与评论未见代码或项目页链接（仅核对 arXiv 摘要页，不代表未发布）（2026-11-02） |
| **周报所述创新点** | 系统分析不同传感器配置能够识别哪些失败原因，并建立基于诊断结果的恢复策略。实验发现，部分失败原因在被动观测下无法唯一确定，因此恢复策略需要根据可观测性决定直接修正还是进一步获取信息。 |

### arXiv 摘要节选（英文原文）

> Failure diagnosers for robot manipulation are increasingly vision--language models (VLMs), trained and evaluated on single-arm failures produced by perturbing a successful demonstration. Bimanual tool use adds failures of other kinds: a tool that slips out of its socket while still held, two correct gestures made at different times, and attempts that fail for two reasons at once.

## 源码运行时序图

**不适用**：arXiv 摘要页与评论未见代码或项目页链接（仅核对 arXiv 摘要页，不代表未发布），无可对齐的官方代码流程。

## 实验与评测

- 周报与摘要给出的数字/场景已写入上表「创新点」与摘要节选；其余实验细节、基线与成功率定义请回到论文正文。
- 读法：先对齐任务设定、传感器与成功定义（仿真/真机），再解读 headline 数字，勿跨论文直接比较。

## 与其他工作对比

| 维度 | 读法 |
|------|------|
| **同周对照** | 见 [Manipulation周报技术地图](../overview/senlanke-weekly-2026-10-26-30-manipulation-technology-map.md)，按方向浏览同期论文 |
| **开源状态** | arXiv 摘要页与评论未见代码或项目页链接（仅核对 arXiv 摘要页，不代表未发布） |

## 结论

**Which Hand Was Late：哪只手延迟了？双臂工具使用中的失败诊断与恢复。**

1. 本页是入库级摘要，复现前请核对论文正文、附录与代码仓库。
2. 指标须连同实验条件解读。
3. 关注 arXiv 版本更新与代码发布。

## 关联页面

- [senlanke-weekly-2026-10-26-30-manipulation-technology-map](../overview/senlanke-weekly-2026-10-26-30-manipulation-technology-map.md)
- [manipulation](../tasks/manipulation.md)
- [vla](../methods/vla.md)

## 参考来源

- [which-hand-was-late-bimanual-failure-diagnosis_arxiv_2610_37533.md](../../sources/papers/which-hand-was-late-bimanual-failure-diagnosis_arxiv_2610_37533.md)
- [wechat_senlanke_weekly_manipulation_2026-10-26_30.md](../../sources/blogs/wechat_senlanke_weekly_manipulation_2026-10-26_30.md)
- [arXiv:2610.37533](https://arxiv.org/abs/2610.37533)
- [arXiv PDF](https://arxiv.org/pdf/2610.37533)：已通读方法部分（实验与附录以略读为准）：任务与标签读取（§3）、探针协议与各传感通道结果（§3.3、§4）、修复策略（§5）、VLM 状态/答案读出分析（§6）

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2610.37533)


## 一手证据核对：表 1–2、附录 A；全文 v1

作者把 386 项受阻尝试放回同一虚拟世界复核，每项最多回放两轮；分别测诊断类别和矫正后的表现。

同世界回放的可识别性不同于未知物理环境的一般错误归因；恢复结果不是任意双臂控制证明。

- [原文核对归档](../../sources/papers/last500-20261212-rank-691.md)。
