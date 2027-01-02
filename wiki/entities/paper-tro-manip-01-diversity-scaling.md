---
type: entity
tags: [paper, manipulation, tro-manip-survey, imitation-learning, data-scaling, hku, agibot, buaa]
status: complete
updated: 2027-01-02
arxiv: "2507.06219"
summary: "实证任务/本体/演示者三维数据多样性对操作 scaling 的影响；分布去偏得 GO-1-Pro（+15%，等效 2.5× 预训练数据）。"
related:
  - ../overview/tro-manip-5-papers-technology-map.md
  - ../overview/tro-manip-category-01-data-scaling.md
  - ../tasks/manipulation.md
  - ../methods/behavior-cloning.md
original:
  - ../../sources/papers/tro_manip_survey_01_diversity_scaling.md
sources:
  - ../../sources/papers/tro_manip_survey_01_diversity_scaling.md
  - ../../sources/blogs/wechat_shenlan_tro_manip_5_papers_survey.md
  - ../../sources/papers/tro_manip_5_papers_catalog.md
authors:
  - "Modi Shi"
  - "Li Chen"
  - "Jin Chen"
  - "Yuxiang Lu"
  - "Chiming Liu"
  - "Guanghui Ren"
  - "Ping Luo"
  - "Di Huang"
  - "Maoqing Yao"
  - "Hongyang Li"
---

# Is Diversity All You Need for Scalable Robotic Manipulation?

**Is Diversity All You Need** 收录于 [深蓝具身智能 · T-RO 2026 操作学习精选](https://mp.weixin.qq.com/s/nswA-jCGC3kr9iQjhRRuXQ) **第 01/5** 篇，归类为 **01 数据规模化**。

> 署名核对（2027-01-02）：[arXiv:2507.06219v2 作者元数据](https://arxiv.org/abs/2507.06219v2)；论文标题与本节点或对应原文归档核对一致。机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

系统实证 **任务 / 本体 / 演示者** 三维数据多样性对操作 scaling 的影响，并提出分布去偏方法得到 **GO-1-Pro**（相对基线 +15%，等效 2.5× 预训练数据）。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| IL | Imitation Learning | 模仿学习 / 从演示学习 |
| LfD | Learning from Demonstrations | 从演示中学习 |
| OOD | Out-of-Distribution | 分布外泛化 |

## 为什么重要

- 挑战「数据多样性越高越好」的直觉，给出 **可操作的 scaling 指南**。
- **任务多样性** 比单任务演示堆量更关键；场景多样性对分布偏移鲁棒性尤其重要。
- **跨本体预训练非必要**：高质量单本体数据微调时的 scaling 可能优于多本体预训练，降低采集成本。
- **演示者多样性可能有害**：人类示教的速度多模态性（velocity multimodality）会干扰策略学习。

## 流程总览

```mermaid
flowchart TD
    A["演示数据集 D<br/>样本 (ot, at:t+T)"] --> B["提取动作速率指标<br/>v = 末端相对位移 L1 范数（各维归一化到 [-1,1]）"]
    A --> C["Action Rate Model (ARM)<br/>冻结 SigLIP 视觉编码器（3 路图像）+ MLP 头"]
    B --> D["MSE 损失训练 ARM：ARM(ot) 回归 v"]
    D --> C
    C --> E["对每个训练样本预测期望动作速率 ARM(ot)"]
    E --> F["选最优块长 L = argmin |ARM(ot) - v(at:t+L)|<br/>搜索范围限制在 0.5T 到 1.5T"]
    F --> G["插值把 at:t+L 重采样为长度 T 的 ã"]
    G --> H["以去偏动作 ã 作监督目标训练策略<br/>预训练 / 微调阶段均可应用，得 GO-1-Pro"]
```

图依据：论文 §V-A（Distribution Debiasing）/ Fig. 10–11；论文其余部分为任务、本体、演示者多样性的实证研究，未画流程

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 01/5 |
| 分组 | 01 数据规模化 |
| 机构 | 香港大学（HKU）；智元机器人（AgiBot）；北京航空航天大学（BUAA）等 |
| 出处 | IEEE T-RO 2026, vol. 42, pp. 1872–1883 · arXiv:2507.06219 |
| 论文/项目 | <https://arxiv.org/abs/2507.06219> |

## 核心机制（归纳）

### 1）三维多样性分解

- **任务多样性**：做什么（场景/技能组合）。
- **本体多样性**：哪款机器人示教与部署。
- **演示者多样性**：不同人类操作者的习惯与随机性。

### 2）分布去偏 → GO-1-Pro

- 针对演示者引入的 **速度歧义 / 速度多模态性**，提出 **distribution debiasing**。
- **GO-1-Pro** 在策展导读中报告 **+15%** 性能提升，等效 **2.5×** 预训练数据效率。

## 工程实践

- **部署与复用边界：** 该节点当前无可独立执行的官方源码入口；工程对照应结合原文公开协议、评测条件与关联组件核验。

### 源码运行时序图

**不适用**：已核对 arXiv:2507.06219 全文，文内仅引用 `OpenDriveLab/AgiBot-World` 数据集仓库，未独立发布论文分析/评测脚本仓。

## 结论

**这篇工作把「多样性越多越好」拆成三条可分别验证的轴，结论是多样性有方向而不是标量：任务多样性值得堆，本体与演示者多样性未必。**

- 三轴分解（任务 / 本体 / 演示者）后，**任务多样性** 比在单任务上堆演示更关键，场景多样性对分布偏移鲁棒性尤其重要。
- 反直觉结论直接影响采购与采集预算：**跨本体预训练非必要**，高质量单本体数据在微调时的 scaling 可能优于多本体预训练。
- **演示者多样性可能有害**——人类示教的速度多模态性会 confound 策略学习；针对这一点做分布去偏得到 **GO-1-Pro**，策展导读报告 +15%、等效 2.5× 预训练数据效率。
- 使用边界：本页为策展编译级，具体 benchmark 与消融以 T-RO / arXiv 原文为准；不要把「更多演示者」直接读成「更多多样性收益」。

## 常见误区与局限
1. 把「更多演示者」等同于「更多多样性收益」——文内指出演示者差异可能 **confound** 策略学习。
2. 策展编译不能替代原文消融；量化指标以 T-RO / arXiv PDF 为准。

## 实验与评测

- 多机器人平台上的大量实验；具体 benchmark 与消融以原文为准（见 [参考来源](#参考来源)）。

## 与其他工作的对比

- **对比单纯扩大数据量与未去偏预训练基线**：在任务、本体与演示者三维多样性受控实验基础上，通过分布去偏得到 GO-1-Pro（相对基线 **+15%**，等效约 **2.5×** 预训练数据效率），说明数据多样性结构比盲目堆量更关键；完整消融以原文 PDF 为准。

## 关联页面

- 技术地图：[tro-manip-5-papers-technology-map.md](../overview/tro-manip-5-papers-technology-map.md)
- 分类 hub：[tro-manip-category-01-data-scaling.md](../overview/tro-manip-category-01-data-scaling.md)
- 任务页：[Manipulation](../tasks/manipulation.md)

## 参考来源

- [tro_manip_survey_01_diversity_scaling.md](../../sources/papers/tro_manip_survey_01_diversity_scaling.md) — T-RO 5 篇策展摘录
- [tro_manip_5_papers_catalog.md](../../sources/papers/tro_manip_5_papers_catalog.md)
- [wechat_shenlan_tro_manip_5_papers_survey.md](../../sources/blogs/wechat_shenlan_tro_manip_5_papers_survey.md)
- 论文：<https://arxiv.org/abs/2507.06219>
- [arXiv PDF](https://arxiv.org/pdf/2507.06219)：已通读方法部分（实验与附录以略读为准）：§V-A Distribution Debiasing（ARM 与动作块重采样）、§V-B/C 应用阶段说明；§III 至 §IV 实证研究仅略读

## 推荐继续阅读

- [T-RO 5 篇技术地图](../overview/tro-manip-5-papers-technology-map.md)
- [Behavior Cloning](../methods/behavior-cloning.md)
