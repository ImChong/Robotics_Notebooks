---
type: entity
project_id: contact-anchored-retargeting-residual-dexterous
tags:
  - paper
  - dexterous
  - retargeting
  - residual-policy
  - human-demonstration
status: complete
updated: 2027-01-02
arxiv: "2609.24093"
code: https://github.com/DexGEM-Lab/real2sim2real
related:
  - ../concepts/dexterous-kinematics.md
  - ../concepts/motion-retargeting.md
  - ../tasks/manipulation.md
  - ../overview/embodied-station-2026-10-18-26-papers-technology-map.md
sources:
  - ../../sources/papers/contact_anchored_retargeting_residual_dexterous_arxiv_2609_24093.md
  - ../../sources/repos/contact_anchored_retargeting_residual_dexterous.md
  - ../../sources/blogs/wechat_embodied_station_26_papers_embodiedswe_2026-10-18.md
original: ../../sources/papers/contact_anchored_retargeting_residual_dexterous_arxiv_2609_24093.md
summary: "Contact-Anchored Retargeting（arXiv:2609.24093）：先用物理残差学习补全人类示范接触，再按接触位置和顺序重定向到机器人手，最后修复动力学可行性。"
authors:
  - "Zihao Yang"
  - "Chengyuan Liu"
  - "Yu Zhou"
  - "Runze Lv"
  - "Tianyu Cui"
  - "Sheng Yi"
  - "Haohua Zhu"
  - "Irvine Lu"
  - "JieQ Sun"
institutions: [dexgem-lab, sjtu, tongji]
---

# Contact-Anchored Retargeting（arXiv:2609.24093）

**Contact-Anchored Retargeting**（*Dexterous Robot Manipulation from Human Demonstrations via Contact-Anchored Retargeting and Residual Policy Learning*，[arXiv:2609.24093](https://arxiv.org/abs/2609.24093)，[代码](https://github.com/DexGEM-Lab/real2sim2real)）来自 [具身智能小站 2026-10-18 盘点](../../sources/blogs/wechat_embodied_station_26_papers_embodiedswe_2026-10-18.md)，属「灵巧与触觉」组。

> 署名核对（2027-01-02）：[arXiv:2609.24093v2 作者元数据](https://arxiv.org/abs/2609.24093v2)，论文标题与本节点或对应原文归档一致；[同版本原文署名区](https://arxiv.org/html/2609.24093v2) 中明确匹配的已注册机构：DexGEM Lab、Shanghai Jiao Tong University、Tongji University。仅计可从明确署名字段归一的机构，未核实全部单位或逐作者关系，不根据邮箱、资助、产品名推断。

## 一句话定义

**先用物理残差学习补全人类示范接触，再按接触位置和顺序重定向到机器人手，最后修复动力学可行性。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Retargeting | Motion Retargeting | 跨形态动作重定向 |

## 为什么重要

- 跨手形态迁移要先保留接触结构，而不是匹配关节。
- 开源结论：**已开源**（步骤 2.5，2026-10-18）。仓库可达（git ls-remote）。
- 同期同组工作见 [编程智能体造数据与 VLA 闭环评测：具身智能小站 10-18 期 26 篇阅读坐标](../overview/embodied-station-2026-10-18-26-papers-technology-map.md)。

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2609.24093](https://arxiv.org/abs/2609.24093) |
| **开源** | **已开源** |
| **要点** | 残差策略补全接触 → 按接触位置与顺序重定向 → 动力学可行性修复。 |
| **文内指标** | 公众号称覆盖四种手形态与真机双手任务；训练仍依赖仿真。 |

## 源码运行时序图

以下为按仓库入口（`DexGEM-Lab/real2sim2real`）推断的通用运行链路；入库日仅核实仓库可达，未逐文件阅读，具体脚本名以 README 为准。

```mermaid
sequenceDiagram
  participant U as 用户
  participant R as DexGEM-Lab/real2sim2real
  participant E as 环境 / 数据
  participant M as 模型 / 策略
  U->>R: clone + 安装依赖（README）
  U->>E: 准备基准 / 数据集或真机接口
  U->>R: 训练或加载预训练权重
  R->>M: 构建 Contact-Anchored Retargeting 模型
  U->>R: 运行评测脚本
  R->>E: 重置环境、取观测
  E-->>M: 观测
  M-->>E: 动作 / 预测
  R-->>U: 指标与日志
```

## 工程实践

- **开源代码**：已开源（`DexGEM-Lab/real2sim2real`），可按仓库 README 配置仿真环境、准备人类示范数据并训练残差策略与接触锚定重定向管线。

## 局限

- 训练与动力学可行性修复仍重度依赖物理仿真环境；跨不同灵巧手形态时需准确标定接触点与物体几何。

## 实验与评测

- 公众号称覆盖四种手形态与真机双手任务；训练仍依赖仿真。
- **读法：** 本页为索引级摘要，依据公众号转述的官方摘要与仓库信息整理；逐项数字与 baseline 以原文 PDF 为准。

## 与其他工作对比

- 横向索引见 [编程智能体造数据与 VLA 闭环评测：具身智能小站 10-18 期 26 篇阅读坐标](../overview/embodied-station-2026-10-18-26-papers-technology-map.md)；同 arXiv 不重复造页。

## 结论

**接触锚定是跨手形态迁移的稳定中间表示。**

1. 开源边界：**已开源** — 仓库可达（git ls-remote）。
2. 核心机制：残差策略补全接触 → 按接触位置与顺序重定向 → 动力学可行性修复。
3. 复现与选型前核对任务协议、硬件与基准口径，勿直接横比公众号摘录数字。

## 关联页面

- [Residual Policy Learning（残差策略学习）](../methods/residual-policy-learning.md) — 残差先补全示范接触，再执行接触锚定重定向与动态修复，需明确每阶段的残差接口。

- [dexterous-kinematics](../concepts/dexterous-kinematics.md)
- [motion-retargeting](../concepts/motion-retargeting.md)
- [manipulation](../tasks/manipulation.md)
- [embodied-station-2026-10-18-26-papers-technology-map](../overview/embodied-station-2026-10-18-26-papers-technology-map.md)

## 参考来源

- [contact_anchored_retargeting_residual_dexterous_arxiv_2609_24093.md](../../sources/papers/contact_anchored_retargeting_residual_dexterous_arxiv_2609_24093.md)
- [wechat_embodied_station_26_papers_embodiedswe_2026-10-18.md](../../sources/blogs/wechat_embodied_station_26_papers_embodiedswe_2026-10-18.md)
- [arXiv:2609.24093](https://arxiv.org/abs/2609.24093)

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2609.24093)
- [https://github.com/DexGEM-Lab/real2sim2real](https://github.com/DexGEM-Lab/real2sim2real)
