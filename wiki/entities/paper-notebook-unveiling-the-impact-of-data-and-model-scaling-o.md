---
type: entity
tags: [paper, humanoid-paper-notebooks, paper-notebook-stub]
status: complete
updated: 2026-12-10
arxiv: "2511.09241"
summary: "数据规模一直是机器人学习的瓶颈。对人形而言，人类视频与动作数据海量、免费、易得，且其语义可用于模态对齐与高层控制学习。但如何挖原始视频、抽出机器人可学的表示、并用于可扩展学习仍是开放问题。为此，作者用一条自动化流水线造出 Humanoid-Union ——一个260+ 小时、多样高质量、带语义标注（源自人类动作视频）的人形动作数据集，并可经同一流水线继续扩展。在此数据上，提出 SCHUR 可扩展学习框架，系统研究大规模数据对人形高层控制的影响。结果：相比此前方法，重建 MPJPE 提升 37%、文本-动作对齐 FID 提升 25%。"
original: ../../sources/papers/humanoid_pnb_unveiling-the-impact-of-data-and-model-scaling-o.md
sources:
  - ../../sources/papers/humanoid_pnb_unveiling-the-impact-of-data-and-model-scaling-o.md
related:
  - ../overview/paper-notebook-category-04-loco-manipulation-and-wbc.md
  - ../overview/humanoid-paper-notebooks-index.md
---

# Unveiling the Impact of Data and Model Scaling on High-Level Control for Humanoid Robots

**Unveiling the Impact of Data and Model Scaling on High-Level Control for Humanoid Robots** 收录于 [Robot Learning Paper Notebooks](https://imchong.github.io/Robot_Learning_Paper_Notebooks/index.html)（分类：04_Loco-Manipulation_and_WBC），深读笔记已完成。本页是 **笔记摘要**：要点编译自深读笔记，细节以笔记原文与论文 PDF 为准。

## 一句话定义

数据规模一直是机器人学习的瓶颈。对人形而言，人类视频与动作数据海量、免费、易得，且其语义可用于模态对齐与高层控制学习。但如何挖原始视频、抽出机器人可学的表示、并用于可扩展学习仍是开放问题。为此，作者用一条自动化流水线造出 Humanoid-Union ——一个260+ 小时、多样高质量、带语义标注（源自人类动作视频）的人形动作数据集，并可经同一流水线继续扩展。在此数据上，提出 SCHUR 可扩展学习框架，系统研究大规模数据对人形高层控制的影响。结果：相比此前方法，重建 MPJPE 提升 37%、文本-动作对齐 FID 提升 25%。

## 英文缩写速查

| 缩写 | 含义 |
|---|---|
| High-Level Control | 高层控制，语义/意图层面的控制 |
| Humanoid-Union | 本文 260+ 小时带语义标注的数据集 |
| SCHUR | 本文提出的可扩展学习框架 |
| Data Scaling | 数据规模化 |
| MPJPE | 每关节平均位置误差，越低越好 |
| FID | 衡量生成质量/对齐的距离指标 |

## 为什么重要

- **"规模化研究"本身是贡献**：把"数据/模型规模 → 性能"做成可量化对象，指导后续投入；
- **语义标注是高层控制的关键**：让控制能被语言/意图驱动，呼应 FRoM-W1、SENTINEL 等语言-动作工作；
- **自动化数据流水线**是人形数据飞轮的引擎，与 SUGAR、UniAct 的数据观一致；
- **260+ 小时**的体量在人形动作领域可观，利于探究 scaling law。

## 流程总览

```mermaid
flowchart TD
    subgraph DATA["Humanoid-Union 数据流水线（约 260 小时 / 17 万序列）"]
        vid["人类视频"] --> mocap["检测跟踪 + 姿态估计与精修<br/>输出 SMPL 格式人体动作"]
        mocap --> vlm["视觉语言模型生成文本描述"]
        pub["公开带语义标注的人体动作数据 + 自采数据"] --> rt
        vlm --> rt["动作重定向：绑定虚拟关键点 → T-pose 尺度校准<br/>→ IK 求关节 → FK 得关键点位姿 → 高度修正与平滑"]
        rt --> trk["通用全身跟踪器过滤与后处理<br/>（AMASS 训练，约 10% 动作被滤除）"]
        trk --> ds["Humanoid-Union：机器人动作 + 文本"]
    end
    subgraph SCHUR["SCHUR 两阶段"]
        rep["动作表示 e = root 位置/朝向 + 关节 + 虚拟关键点位姿"] --> enc["动作编码器 → 潜向量 z"]
        enc --> fsq["FSQ 量化：ẑ = round(f(z))<br/>无 argmin，缓解码本坍塌"]
        fsq --> tok["离散动作 token"]
        fsq --> dec["动作解码器 → 重建机器人动作"]
        txt["文本 → T5-XL 文本 token（前缀）"] --> ar["LLaMA 式 decoder-only Transformer<br/>前缀双向注意力 + RMSNorm，自回归生成动作 token"]
        tok --> ar
    end
    ds --> rep
    ds --> txt
    ar --> dec
    dec --> out["文本驱动的机器人动作"]
    trk -.同一跟踪器用于真机执行.-> out
```

图依据：论文 §III-A 至 §III-D / §IV-A 至 §IV-D / Fig.2、Fig.4。

## 核心机制

1. **Humanoid-Union 大规模数据集**：260+ 小时、带语义、可扩展，源自人类视频；
2. **SCHUR 可扩展学习框架**：系统研究数据/模型规模对高层控制的影响；
3. **自动化数据流水线**：把免费人类视频转为机器人可学的带语义动作；
4. **量化提升**：重建 MPJPE +37%、对齐 FID +25%，真机验证。

方法拆解（深读笔记小节）：Humanoid-Union 数据集（自动化流水线）；SCHUR 可扩展学习框架；结果；🧭 整体流程（mermaid）。

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 解决什么问题

人形高层控制的核心瓶颈是**数据**： - 人类视频/动作虽**海量免费**，但**如何挖掘、抽取机器人可学表示、做可扩展学习**没解决； - 还缺**带语义标注**的大规模人形动作数据来支撑高层（语义）控制。

论文要：① 造出**大规模带语义**的人形动作数据；② 用它**系统揭示数据/模型规模**对高层控制的影响。

## 核心信息

| 字段 | 内容 |
|------|------|
| 分类 | 04_Loco-Manipulation_and_WBC |
| 深读笔记 | <https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/04_Loco-Manipulation_and_WBC/Unveiling_the_Impact_of_Data_and_Model_Scaling_on_High-Level_Control_for_Humanoid/Unveiling_the_Impact_of_Data_and_Model_Scaling_on_High-Level_Control_for_Humanoid.html> |
| arXiv | <https://arxiv.org/abs/2511.09241> |
| 作者 | Yuxi Wei、Zirui Wang、Kangning Yin、Yue Hu、Jingbo Wang、Siheng Chen（上交大 / 上海 AI Lab 等） |
| 发表 | 2025 年 11 月 |
| 笔记阅读日期 | 2026-06-21 |

## 实验与评测

- 本页是深读笔记的摘要，没有搬运原文的量化结果；量化 benchmark、消融与实机指标以 **深读笔记与论文 PDF** 为准（链接见 [参考来源](#参考来源)）。

## 结论

**这篇的主张是「数据先于模型」：先用自动化流水线把免费的人类动作视频变成 260+ 小时、带语义标注的 Humanoid-Union，再用 SCHUR 把「数据/模型规模 → 高层控制性能」做成可量化的研究对象。**

- 真正起作用的是数据侧闭环：自动化流水线决定数据能否持续扩展，语义标注决定控制能否被语言/意图驱动；SCHUR 是承接这批数据的可扩展框架，而非独立的算法卖点。
- 「规模化研究本身是贡献」这一定位意味着页面报告的收益（重建 MPJPE 提升 37%、文本-动作对齐 FID 提升 25%）应读作规模投入的回报证据，而不是某个模块的单点改进。
- 适用边界在**高层控制**：数据源自人类动作视频，本页给出的指标衡量的是动作重建与文本-动作对齐质量；底层全身控制的具体表现需回到笔记与原文。
- 数据观上与 SUGAR、UniAct 一致，语义控制上与 FRoM-W1、SENTINEL 等语言-动作工作呼应——本页把它读成人形数据飞轮的一环，而非孤立方法。
- 本页是深读笔记的清单索引编译；消融与完整 benchmark 以笔记页与论文 PDF 为准。

## 与其他工作对比

- 与 [paper-notebook-category-04-loco-manipulation-and-wbc](../overview/paper-notebook-category-04-loco-manipulation-and-wbc.md)、[humanoid-paper-notebooks-index](../overview/humanoid-paper-notebooks-index.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 局限

- **主要边界：** 方法在极端未见分布、算力/传感硬件约束及跨本体迁移场景下仍存在性能退化风险，实际部署前需进行充分验证。

## 关联页面

- 分类父节点：[paper-notebook-category-04-loco-manipulation-and-wbc](../overview/paper-notebook-category-04-loco-manipulation-and-wbc.md)
- 总索引：[humanoid-paper-notebooks-index.md](../overview/humanoid-paper-notebooks-index.md)

## 关联页面

- [GMR 动作重定向](../methods/motion-retargeting-gmr.md)：对照跨本体运动映射。
- [机器人策略学习流程](../methods/robot-policy-learning.md)：了解任务、训练信号与策略评估。

## 参考来源

- [humanoid_pnb_unveiling-the-impact-of-data-and-model-scaling-o.md](../../sources/papers/humanoid_pnb_unveiling-the-impact-of-data-and-model-scaling-o.md)
- 深读笔记：<https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/04_Loco-Manipulation_and_WBC/Unveiling_the_Impact_of_Data_and_Model_Scaling_on_High-Level_Control_for_Humanoid/Unveiling_the_Impact_of_Data_and_Model_Scaling_on_High-Level_Control_for_Humanoid.html>
- 论文：<https://arxiv.org/abs/2511.09241>
- [arXiv PDF](https://arxiv.org/pdf/2511.09241)：已通读方法部分（实验与附录以略读为准）：§III-A 至 §III-D、§IV-A 至 §IV-D

## 推荐继续阅读

- [机器人论文阅读笔记：Unveiling the Impact of Data and Model Scaling on High-Level Control for Humanoid Robots](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/04_Loco-Manipulation_and_WBC/Unveiling_the_Impact_of_Data_and_Model_Scaling_on_High-Level_Control_for_Humanoid/Unveiling_the_Impact_of_Data_and_Model_Scaling_on_High-Level_Control_for_Humanoid.html)
