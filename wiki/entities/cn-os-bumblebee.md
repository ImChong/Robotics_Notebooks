---
type: entity
tags: [repo, china-embodied-opensource, open-source, project]
status: complete
updated: 2026-12-12
related:
  - ../overview/china-domestic-embodied-opensource-76-companies-technology-map.md
  - ../entities/humanoid-motion-intelligence.md
  - ../queries/china-domestic-opensource-424-coverage.md
original: ../../sources/sites/rank500-20261212-484.md
sources:
  - ../../sources/sites/rank500-20261212-484.md
  - ../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md
  - ../../sources/repos/bumblebee.md
summary: "BumbleBee：动作簇专家和蒸馏的全身跟踪研究，有仿真定量和真机展示，公开仓仍未给可运行实现。"
institutions:
  - beingbeyond
---

# BumbleBee

## 一句话定义

BumbleBee 用动作簇专家与通用策略蒸馏研究人形全身动作跟踪；项目报告与实现发布状态分开。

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
| 类别 | 全身动作跟踪/技能训练 |
| 官方组织 | https://github.com/BeingBeyond |

### 项目流程图

依据 [BeingBeyond/BumbleBee](https://github.com/BeingBeyond/BumbleBee) 仓库 README 描述的 Expert-Generalist 学习管线（代码尚未释出）：

```mermaid
flowchart LR
  MOT["多样化人类动作数据"] --> CLUS["Autoencoder 行为聚类"]
  CLUS --> EXP["各行为簇分别训练 Expert 策略"]
  EXP --> S2R["真机数据采集 + 迭代 Delta Action 建模 (Sim2Real 适配)"]
  S2R --> DIST["多专家蒸馏为统一 Generalist 控制器"]
  DIST --> EVAL["仿真器与真机人形机器人验证 (代码待开源)"]
```

## 源码运行时序图

**不适用。** 经核查 [BeingBeyond/BumbleBee](https://github.com/BeingBeyond/BumbleBee)（`main` 分支，共 40 个文件），仓库仅包含 `.gitignore`、`README.md` 与 `docs/` 下的静态项目主页资源（`docs/index.html`、CSS/JS、配图、`docs/pdfs/` 及演示视频）；`README.md` 在 `## Code` 节声明“We will release our code soon.”，仓库内尚无动作聚类、Expert RL 训练、Delta Action 建模或蒸馏控制器的可运行源码与脚本入口，无法绘制基于源码的运行时序图。

## 原文边界核对

表 1 报告 BB 在 Isaac Gym 和 MuJoCo 的成功率为 89.58% 与 66.84%；两列来自不同仿真器，不能写成真机成功率。

作者有真实展示，但论文限制提到缺少高精度定位；仓库 README 仍说代码后续发布。

## 工程实践

1. 从官方 GitHub/Gitee 组织检索 `BumbleBee` 仓库并核对 README 许可与依赖。
2. 对照本库 [424 项覆盖索引](../queries/china-domestic-opensource-424-coverage.md) 查看同公司其它入口是否共用训练/部署链路。
3. 若与既有方法页（如 RL 框架、VLA、SDK）主题相同，优先读关联页中的「开源入口」小节，避免重复维护平行叙事。

## 局限与风险

- 公众号清单为 **策展快照**（2026-09-06）；仓库更名、归档或许可证变化须回官方组织页核实。
- 本轮按固定提交核对公开资料；不将文档示例视为独立复现。

## 关联页面

- [国内具身开源全景技术地图](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)
- [HMI 开源项目主表导读](../queries/hmi-opensource-projects-coverage.md)
- [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md)

- [人形全身动作跟踪](../methods/whole-body-motion-tracking.md)：了解参考动作、控制和稳定性。
- [机器人策略学习流程](../methods/robot-policy-learning.md)：对照动作策略训练与评估。

## 参考来源

- [固定一手资料核对](../../sources/sites/rank500-20261212-484.md)

- [BumbleBee 源码归档](../../sources/repos/bumblebee.md)（<https://github.com/BeingBeyond/BumbleBee>）

- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)

## 推荐继续阅读

- [智在无界 官方组织](https://github.com/BeingBeyond)
