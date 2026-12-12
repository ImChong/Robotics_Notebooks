---
type: entity
tags:
  - paper
  - quadruped
  - locomotion
status: complete
updated: 2026-12-12
arxiv: "2610.36852"
project_id: blackbox-policy-sensor-diagnosis-repair
related:
  - ../overview/senlanke-weekly-2026-10-26-30-humanoid-quadruped-technology-map.md
  - ../tasks/locomotion.md
  - ../methods/reinforcement-learning.md
original:
  - ../../sources/papers/last500-inbound-health-20261212-165.md
sources:
  - ../../sources/papers/last500-inbound-health-20261212-165.md
  - ../../sources/papers/blackbox-policy-sensor-diagnosis-repair_arxiv_2610_36852.md
  - ../../sources/blogs/wechat_senlanke_weekly_humanoid_quadruped_2026-10-26_30.md
summary: "黑箱策略传感器诊断修复：黑盒机器人策略失效时：基于透明代理的在线传感器诊断与修复（arXiv:2610.36852）：用显式分离周期步态与传感器修正项的透明代理近似策略，再利用代理梯度诊断并修正输入；在 Go2 上将故障条件成功数由 259/640 提高到 382/640。"
---

# 黑箱策略传感器诊断修复：黑盒机器人策略失效时：基于透明代理的在线传感器诊断与修复

**黑箱策略传感器诊断修复**（*When Black-Box Robot Policies Fail: Online Sensor Diagnosis and Repair with a Transparent Surrogate*，[arXiv:2610.36852](https://arxiv.org/abs/2610.36852)）收录于 senlanke「具身运控lab」10-26–10-30 前沿论文动态（人形/四足）。本页依据**周报条目 + arXiv 摘要页**整理，流程图依据论文方法部分（见参考来源），未逐页核对实验数字；指标与结论以论文为准。

## 一句话定义

**黑箱策略传感器诊断修复：黑盒机器人策略失效时：基于透明代理的在线传感器诊断与修复——用显式分离周期步态与传感器修正项的透明代理近似策略，再利用代理梯度诊断并修正输入；在 Go2 上将故障条件成功数由 259/640 提高到 382/640。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RL | Reinforcement Learning | 强化学习 |
| WBC | Whole-Body Control | 全身控制 |

## 为什么重要

- 周报所述待解决的问题：冻结的黑盒运动策略遇到传感器故障时，无法通过访问策略内部结构定位和修复错误输入。

## 流程总览

```mermaid
flowchart TD
    A["冻结黑盒策略 URMA<br/>(只看输入与动作, 不取内部结构)"] --> B["离线拟合结构化代理<br/>64k 状态-动作对 + 32k 交替控制数据"]
    B --> C["代理: 周期步态 uF(φ,v) + 截断修正项 r<br/>r = 相位基线 b + 各传感器贡献 c_i"]
    C --> D["相位估计: 左前足触地重置步态相位"]
    D --> E["MBD 诊断: 20 个相位桶内与健康参考比较<br/>修正偏离超 2 倍标准差则标记"]
    E --> F["按传感器单元累加得分 S_U<br/>在 34 个传感器单元中排序"]
    F --> G["PRR 修复所选传感器<br/>随相位变化: 替换为健康相位均值<br/>否则: 估计并减去加性偏置"]
    G --> H["修复后输入送回冻结策略输出动作"]
    E --> I["在线 MBD: 50 步窗口内标记比例<br/>下四分位超校准阈值则触发"]
    I --> F
```

图依据：论文 §2 Method / Fig.1 / 式(1)-(3)

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2610.36852](https://arxiv.org/abs/2610.36852) · [PDF](https://arxiv.org/pdf/2610.36852) |
| **作者（arXiv）** | Ziegler, Marc, Özen, Batu, Mentes, Sami, Waschulzik, Thomas, Knoll, Alois |
| **机构（周报所述，未逐条核实）** | 慕尼黑工业大学、Siemens Mobility |
| **arXiv 评论栏** | （无） |
| **开源** | arXiv 摘要页与评论未见代码或项目页链接（仅核对 arXiv 摘要页，不代表未发布）（2026-11-02） |
| **周报所述创新点** | 用显式分离周期步态与传感器修正项的透明代理近似策略，再利用代理梯度诊断并修正输入；在 Go2 上将故障条件成功数由 259/640 提高到 382/640。 |

### arXiv 摘要节选（英文原文）

> Robot foundation models may generalize across tasks and embodiments, but their actions still depend on sensors that can fail. When the policy is frozen or inaccessible, can an external monitor diagnose and repair corrupted inputs without access to its internals?

## 源码运行时序图

**不适用**：arXiv 摘要页与评论未见代码或项目页链接（仅核对 arXiv 摘要页，不代表未发布），无可对齐的官方代码流程。

## 实验与评测

- 周报与摘要给出的数字/场景已写入上表「创新点」与摘要节选；其余实验细节、基线与成功率定义请回到论文正文。
- 读法：先对齐任务设定、传感器与成功定义（仿真/真机），再解读 headline 数字，勿跨论文直接比较。

## 与其他工作对比

| 维度 | 读法 |
|------|------|
| **同周对照** | 见 [人形/四足周报技术地图](../overview/senlanke-weekly-2026-10-26-30-humanoid-quadruped-technology-map.md)，按方向浏览同期论文 |
| **开源状态** | arXiv 摘要页与评论未见代码或项目页链接（仅核对 arXiv 摘要页，不代表未发布） |

## 结论

**黑箱策略传感器诊断修复：黑盒机器人策略失效时：基于透明代理的在线传感器诊断与修复。**

1. 本页是入库级摘要，复现前请核对论文正文、附录与代码仓库。
2. 指标须连同实验条件解读。
3. 关注 arXiv 版本更新与代码发布。

## 工程实践

用干净工况代理拟合做预检，再单列故障检测、误报与任务恢复的评测。

## 局限与风险

代理拟合良好不是安全认证，研究只能支持作者设定的故障和受测任务。

### 原文核对：证据与适用边界

Table 1 覆盖三种本体，Go2 的 R² 定义为在 16 个干净回合上的动作预测拟合，而不是故障恢复指标。

代理拟合良好不是安全认证，研究只能支持作者设定的故障和受测任务。

## 关联页面

- [senlanke-weekly-2026-10-26-30-humanoid-quadruped-technology-map](../overview/senlanke-weekly-2026-10-26-30-humanoid-quadruped-technology-map.md)
- [locomotion](../tasks/locomotion.md)
- [reinforcement-learning](../methods/reinforcement-learning.md)

## 参考来源

- [固定版原文核对](../../sources/papers/last500-inbound-health-20261212-165.md)

- [blackbox-policy-sensor-diagnosis-repair_arxiv_2610_36852.md](../../sources/papers/blackbox-policy-sensor-diagnosis-repair_arxiv_2610_36852.md)
- [wechat_senlanke_weekly_humanoid_quadruped_2026-10-26_30.md](../../sources/blogs/wechat_senlanke_weekly_humanoid_quadruped_2026-10-26_30.md)
- [arXiv:2610.36852](https://arxiv.org/abs/2610.36852)
- [arXiv PDF](https://arxiv.org/pdf/2610.36852)：已通读方法部分（实验与附录以略读为准）：§2 结构化代理、MBD 诊断、PRR 修复与在线检测，§3 实验与结果表

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2610.36852)
