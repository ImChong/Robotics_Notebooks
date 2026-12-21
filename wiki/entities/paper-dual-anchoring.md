---
type: entity
project_id: dual-anchoring
arxiv: "2604.17473"
doi: "10.1007/978-3-032-36984-0_24"
venue: "ECCV 2026"
tags: [paper, vln, navigation, embodied-ai, dagger, xjtu, casia, ucas, jhu, jd, xpeng]
status: complete
updated: 2026-12-21
summary: "Dual-Anchoring 用已完成的指令前缀和最近经过的地标特征监督导航策略，在 R2R-CE 未见验证集上将 StreamVLN 的成功率从 56.9% 提至 65.6%。"
original:
  - ../../sources/papers/dual-anchoring-arxiv-2604-17473.md
sources:
  - ../../sources/papers/dual-anchoring-arxiv-2604-17473.md
  - ../../sources/sites/dual-anchoring.md
related:
  - ../tasks/vision-language-navigation.md
  - ../methods/dagger.md
  - ./paper-joint-on-off-vln.md
  - ./joyai.md
---

# Dual-Anchoring：用指令进度和地标记忆缓解视觉语言导航中的状态漂移

## 一句话定义

Dual-Anchoring 让导航模型在训练时同时学会回答“指令执行到哪一步了”和“刚才经过了什么地标”，减少沿长路径行走时过早转向、漏做动作等错误。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| VLN | Vision-Language Navigation | 机器人根据画面和语言指令选择行走动作 |
| IPA | Instruction Progress Anchoring | 用指令中已完成的部分监督进度判断 |
| MLA | Memory Landmark Anchoring | 训练模型记住已走过的地标 |
| SAM | Segment Anything Model | 从地标帧提取用于监督的空间特征 |
| DAgger | Dataset Aggregation | 把策略自己走出的偏差及专家纠正纳入训练 |
| SR | Success Rate | 成功到达并停在目标附近的比例 |
| SPL | Success weighted by Path Length | 按路径效率加权的成功率，绕路会降低得分 |

## 为什么重要

假设指令要求“离开卫生间，走到走廊尽头再左转”。走廊中途也有开口，模型可能误以为直行已经结束，这是**进度漂移**。它还可能忘记自己刚从哪个房间出来，混淆相似的岔口，这是**记忆漂移**。仅检查下一步动作对错，很难区分这两种原因。

| 核心信息 | 说明 |
|---|---|
| 论文 | *Dual-Anchoring: Addressing State Drift in Vision-Language Navigation*，[arXiv v4](https://arxiv.org/abs/2604.17473v4)（2026-06-23），[ECCV 2026](https://doi.org/10.1007/978-3-032-36984-0_24) |
| 机构 | 西安交通大学、中国科学院自动化研究所、中国科学院大学、约翰霍普金斯大学、京东探索研究院（Joy Future Academy, JD）、小鹏汽车 |

## 核心原理

**进度锚定（IPA）**。在轨迹帧上标出帧号和已执行动作，让 Qwen3-VL 只看截至当前的画面，再由 Qwen3 把已完成部分整理成原指令的连续前缀。训练时在动作答案前加上这段文字，共有 360 万条进度样本。

**地标锚定（MLA）**。离线拆解指令，用完整视频找各个地标首次出现的帧，剔除时间顺序冲突的标注，得到 93.7 万条地标样本。对每个训练时刻，选择截至该时刻最近经过的地标。空间查询解码器从模型的隐藏状态重建这个地标帧的 SAM 特征，用均方误差监督。这里的世界模型回溯过去，预测目标是特征图。

## 流程总览

```mermaid
flowchart TD
    Obs["指令和单目视频"] --> Core["StreamVLN 主干"]
    Core --> Action["动作预测"]
    Core --> Progress["生成进度描述"]
    Core --> Memory["空间查询解码器"]
    Progress --> IPA["进度生成损失"]
    Prefix["离线进度标注"] --> IPA
    Memory --> MLA["地标特征均方误差"]
    Landmark["地标帧 SAM 特征"] --> MLA
    Action --> Nav["导航动作损失"]
    Nav --> Train["联合训练"]
    IPA --> Train
    MLA --> Train
    Action -->|部署| Robot["前进、转向或停止"]
```

图据论文图 2–3 和式 5。常规部署可去掉两个辅助分支。论文图 4 和补充材料图 S4 为分析模型行为，额外读出了进度或地标信息。

## 源码运行时序图

**不适用**。截至 2026-12-21，论文承诺发布代码、数据生成流程和数据集，[京东与作者发布入口](../../sources/sites/dual-anchoring.md)尚未列出官方实现、权重或数据下载。补充材料给出了控制流程，未提供可核实的程序入口。

## 工程实践

1. 先在导航数据上联合训练动作、进度和地标重建。再由第一阶段策略自主采样，过早停止、动作序列为空或累计偏差过大时，由最短路专家带回参考路径。第二阶段混入约 24 万条 DAgger 样本及通用视觉语言数据。
2. 真机实验用宇树 Go2 前置 D435i 采集彩色图像，远端 H20 服务器返回离散动作，机载控制器转成速度指令。补充材料图 S1 的 10 Hz 指机载速度命令频率，远端网络传输平均延迟约 200 毫秒，需分别测量。

## 与 StreamVLN 的对比评测与消融

论文表 2 的连续环境未见场景验证集结果如下，箭头从 StreamVLN 指向 Dual-Anchoring。

| 基准 | SR | SPL | SR 绝对变化 |
|---|---|---|---|
| R2R-CE | 56.9% → 65.6% | 51.9% → 62.1% | +8.7 个百分点 |
| RxR-CE | 52.9% → 61.7% | 46.0% → 53.3% | +8.8 个百分点 |

表 3 中，固定训练样本总数的标准混合设置下，R2R-CE 的 SR 从 **40.8%** 分别升至仅 IPA 的 **45.4%**、仅 MLA 的 **47.7%**，两者合用为 **49.5%**。全量设置会额外加入训练样本。图 5 在 9.81–21.04 米长路径组报告 SR **相对提升 24.7%**、SPL **相对提升 33.2%**。

## 结论

在控制训练样本总数的消融中，两种监督合用的成功率最高，长路径上的相对收益尤其值得单独验证。

- 遇到过早转弯，先核对模型报出的已完成前缀，再检查最近地标是否与轨迹相符。
- 比较两种监督时固定训练样本数，并分路径长度报告 SR 和 SPL。
- 做真机评估时补记网络延迟、控制频率和多次任务成功率，单独统计提前停止与漏转弯。

## 局限与风险

进度标注假设指令按顺序完成，地标筛选也要求首次出现时间严格递增，回访同一位置或允许改变任务顺序时需重新核查。表 4 中由模型判定目标地标可见的比例为 75.6%，监督仍有噪声。Go2 只展示定性案例，缺少多次真机测试的汇总成功率。

## 关联页面

- [视觉语言导航](../tasks/vision-language-navigation.md) · [导航纵深路线 Stage 4](../../roadmap/depth-navigation.md) — 对照连续环境中的动作和评测标准。
- [DAgger](../methods/dagger.md) — 解释为何还要采集策略偏离演示路径后的专家纠正。
- [JOP-VLN](./paper-joint-on-off-vln.md) — 对照另一种纠错思路，在策略访问过的状态重新标注动作。
- [京东 JoyAI 具身智能团队](./joyai.md) — 查看同一团队的导航与操作研究。

## 参考来源

- [arXiv v4 全文与 ECCV 补充材料核对](../../sources/papers/dual-anchoring-arxiv-2604-17473.md)
- [京东探索研究院及作者的发布入口](../../sources/sites/dual-anchoring.md)

## 推荐继续阅读

- [论文原文 §3–4](https://arxiv.org/pdf/2604.17473v4) · [ECCV 补充材料 A–B](https://media.springernature.com/original/springer-static/esm/chp%3A10.1007%2F978-3-032-36984-0_24/MediaObjects/691072_1_En_24_MOESM1_ESM.pdf) — 按表 S1 查训练配置，按图 S1 查真机控制，按图 S3 看模型记住了哪一帧。
