---
type: entity
tags:
  - resource
  - awesome-list
  - humanoid
  - sim2real
status: complete
updated: 2026-12-12
code: https://github.com/YanjieZe/awesome-humanoid-robot-learning
related:
  - ../comparisons/sim2real-four-routes-identifiability.md
  - ../overview/freedof-sim2real-44-papers-technology-map.md
  - ../concepts/sim2real.md
original:
  - ../../sources/repos/last500-inbound-health-20261212-152.md
sources:
  - ../../sources/repos/last500-inbound-health-20261212-152.md
  - ../../sources/papers/freedof_sim2real_44_awesome-humanoid-robot-learning.md
  - ../../sources/papers/freedof_sim2real_44_catalog.md
  - ../../sources/blogs/wechat_freedof_sim2real_four_routes_dr_to_residual_2026-08-23.md
summary: "Yanjie Ze 维护的人形机器人学习论文与代码精选列表，Sim2Real 与人形 loco-manip 更新频繁。"
---

# Awesome Humanoid Robot Learning

**Awesome Humanoid Robot Learning**（GitHub 策展仓库）收录于 [自由度FreeDof · Sim2Real 四条路线梳理](../../sources/blogs/wechat_freedof_sim2real_four_routes_dr_to_residual_2026-08-23.md) 参考文献 **[44/44]**，归类 **资源**。

## 一句话定义

Yanjie Ze 维护的人形机器人学习论文与代码精选列表，Sim2Real 与人形 loco-manip 更新频繁。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Sim2Real | Simulation to Real | 仿真到真机 |
| WBC | Whole-Body Control | 全身控制 |
| VLA | Vision-Language-Action | 视觉–语言–动作模型 |

## 为什么重要

- 文内人形方向持续更新资源索引。
- 在 [44 篇技术地图](../overview/freedof-sim2real-44-papers-technology-map.md) 与 [四条路线对比](../comparisons/sim2real-four-routes-identifiability.md) 中作为 **资源** 节点。
- 开源结论：**已开源**（步骤 2.5，2026-09-20）。

## 核心机制

| 项 | 内容 |
|----|------|
| **出处** | GitHub 策展仓库 |
| **文内章节** | 资源 |
| **要点** | 社区策展 README + 分类链接。 |
| **开源** | **已开源** |


## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant U as 用户/脚本
  participant R as 官方仓库
  participant T as 训练/辨识/推理
  participant S as 仿真或真机
  U->>R: clone + 依赖安装
  U->>T: 配置/权重/数据
  T->>S: rollout 或辨识实验
  S-->>U: 日志与指标
```


## 实验与评测

- **不适用（策展仓库无自有实验）**：本节点是社区策展 README + 分类链接，既不提出方法也不报告指标，没有可转存的实验表。
- **可核查的对象**：链接时效、分类是否仍在维护、以及 README 覆盖范围与库内[44 篇技术地图](../overview/freedof-sim2real-44-papers-technology-map.md) 的出入。
- **读法：** 把它当选题入口而不是证据来源；任何被它收录的工作，指标仍以各自原文为准。

## 与其他工作对比

| 维度 | 读法 |
|------|------|
| **文内角色** | 44 篇中唯一的 **资源** 类条目（[44/44]）：其余节点是方法 / 理论文献，本条是资源入口，不与它们并列比较 |
| **横比口径** | 与库内其他 awesome-* 策展实体的分工见 [44 篇技术地图](../overview/freedof-sim2real-44-papers-technology-map.md)；策展仓之间比的是覆盖面与维护度，不是性能 |
| **开源状态** | **已开源** — 以仓库实际链接与 LICENSE 为准 |

## 结论

**作扩展阅读索引，与站内 awesome 实体互参而不重复造 survey 页。**

1. 文内角色：资源 路线上的参考节点，非重复 arXiv 页面。
2. 机制要点：社区策展 README + 分类链接。…
3. 部署/复现前请对照原文与项目页，勿直接外推公众号数字。

## 工程实践

将清单用作发现入口；阅读每篇论文时另核对作者原文、代码范围及重复收录。

## 局限与风险

开源符号是维护者的索引标记，不替代执行、复现或代码许可核验。

### 原文核对：证据与适用边界

Basic Info 说明按任务分组、优先收录有真实机器人试验者，用星号标记维护者认定的公开代码；分类含模拟基准和人体动作分析。

开源符号是维护者的索引标记，不替代执行、复现或代码许可核验。

## 关联页面

- [Sim2Real 四条路线（可辨识性）](../comparisons/sim2real-four-routes-identifiability.md)
- [44 篇技术地图](../overview/freedof-sim2real-44-papers-technology-map.md)
- [Sim2Real](../concepts/sim2real.md)

- [Sim2Real 迁移工作流](../methods/sim2real-transfer-workflow.md)：对照仿真与真实环境的迁移验证。
- [机器人策略学习流程](../methods/robot-policy-learning.md)：了解任务、训练信号与策略评估。

## 参考来源

- [固定版原文核对](../../sources/repos/last500-inbound-health-20261212-152.md)

- [freedof_sim2real_44_awesome-humanoid-robot-learning.md](../../sources/papers/freedof_sim2real_44_awesome-humanoid-robot-learning.md)
- [wechat_freedof_sim2real_four_routes_dr_to_residual_2026-08-23.md](../../sources/blogs/wechat_freedof_sim2real_four_routes_dr_to_residual_2026-08-23.md)
- [freedof_sim2real_44_catalog.md](../../sources/papers/freedof_sim2real_44_catalog.md)

## 推荐继续阅读

- [https://github.com/YanjieZe/awesome-humanoid-robot-learning](https://github.com/YanjieZe/awesome-humanoid-robot-learning)
- [44 篇 Sim2Real 技术地图](../overview/freedof-sim2real-44-papers-technology-map.md)
