---
type: entity
tags: [repo, china-embodied-opensource, open-source, project]
status: complete
updated: 2026-12-12
related:
  - ../overview/china-domestic-embodied-opensource-76-companies-technology-map.md
  - ../entities/humanoid-motion-intelligence.md
  - ../queries/china-domestic-opensource-424-coverage.md
original: ../../sources/sites/rank500-20261212-481.md
sources:
  - ../../sources/sites/rank500-20261212-481.md
  - ../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md
  - ../../sources/repos/being-m0.md
summary: "Being-M0：百万级人体动作数据及大模型文本动作生成研究，公开论文，仓库说明计划释放实现与部分数据。"
institutions:
  - beingbeyond
---

# Being-M0

## 一句话定义

Being-M0 是基于 MotionLib 与离散动作表示的文本动作生成研究，不等同于目标本体重定向工具。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| SDK | Software Development Kit | 真机控制与状态读取接口 |
| RL | Reinforcement Learning | 强化学习训练与策略优化 |
| VLA | Vision-Language-Action | 视觉–语言–动作统一策略 |
| Sim2Real | Simulation to Real | 仿真策略迁移真机 |
| URDF | Unified Robot Description Format | 机器人描述与仿真资产 |

## 为什么重要

- 收录于 [国内具身智能开源全景（76 家 · 424 项）](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md) 的 **第二层** 分组。
- 与 [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md) 同源策展；本页为 **独立详情节点**，便于从公司清单跳到机制与入口说明。

## 核心原理

| 字段 | 内容 |
|------|------|
| 机构 | 智在无界 |
| 类别 | 动作重定向 |
| 官方组织 | https://github.com/BeingBeyond |

```mermaid
flowchart LR
  SRC["人体 / MoCap 动作<br/>(项目主页定义方向)"] --> REPO["BeingBeyond/Being-M0<br/>(当前仅静态主页，代码待发布)"]
  REPO --> REL["对照动作重定向流程与 GMR"]
```

## 源码运行时序图

**不适用。** 经核查 [BeingBeyond/Being-M0](https://github.com/BeingBeyond/Being-M0)（`main` 分支，共 103 个文件），仓库仅包含 `README.md` 与 `docs/` 下的静态项目主页资源（`docs/index.html`、CSS/JS、配图与展示 GIF）；`README.md` 在 `## Code` 节声明“We will release our code and part of our dataset soon.”，仓库内尚无动作生成、动作重定向、数据预处理或模型推理的可运行代码与脚本入口，无法绘制基于源码的运行时序图。

## 原文边界核对

ICML 2025 表 2 中 13B 条件下 MotionLib-eval 的 R@1 从 0.124（0.08M）增至 0.185（1.2M）；同样训练量下的 7B 为 0.171。

这是该基准的动作检索对齐指标，不是机器人跟踪。项目仓说明代码和部分数据计划释放，不把论文公开等同于全量可复现。

## 工程实践

1. 从官方 GitHub/Gitee 组织检索 `Being-M0` 仓库并核对 README 许可与依赖。
2. 对照本库 [424 项覆盖索引](../queries/china-domestic-opensource-424-coverage.md) 查看同公司其它入口是否共用训练/部署链路。
3. 若与既有方法页（如 RL 框架、VLA、SDK）主题相同，优先读关联页中的「开源入口」小节，避免重复维护平行叙事。

## 局限与风险

- 公众号清单为 **策展快照**（2026-09-06）；仓库更名、归档或许可证变化须回官方组织页核实。
- 本轮按固定提交核对公开资料；不将文档示例视为独立复现。

## 关联页面

- [国内具身开源全景技术地图](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)
- [HMI 开源项目主表导读](../queries/hmi-opensource-projects-coverage.md)
- [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md)

- [机器人动作重定向流程](../methods/robot-motion-retargeting-workflow.md)：了解本体映射与可行性检查。
- [GMR 动作重定向](../methods/motion-retargeting-gmr.md)：对照跨本体的运动映射。

## 参考来源

- [固定一手资料核对](../../sources/sites/rank500-20261212-481.md)

- [Being-M0 源码归档](../../sources/repos/being-m0.md)（<https://github.com/BeingBeyond/Being-M0>）

- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)

## 推荐继续阅读

- [智在无界 官方组织](https://github.com/BeingBeyond)
