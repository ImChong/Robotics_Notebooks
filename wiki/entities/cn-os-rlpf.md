---
type: entity
tags: [repo, china-embodied-opensource, open-source, project]
status: complete
updated: 2026-12-12
related:
  - ../overview/china-domestic-embodied-opensource-76-companies-technology-map.md
  - ../entities/humanoid-motion-intelligence.md
  - ../queries/china-domestic-opensource-424-coverage.md
original: ../../sources/sites/rank500-20261212-539.md
sources:
  - ../../sources/sites/rank500-20261212-539.md
  - ../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md
  - ../../sources/repos/rlpf.md
summary: "RLPF：用物理和对齐反馈微调文本动作生成，分开评估生成和仿真跟踪；仓库仍注明待释出代码。"
institutions:
  - beingbeyond
---

# RLPF

## 一句话定义

RLPF 把冻结的全身跟踪器与语义/动作对齐反馈用于微调文本动作生成模型，公开的是论文与项目资料。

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

### 架构流程图

```mermaid
flowchart LR
  TXT["文本指令 (Text Instructions)"] --> GEN["文本条件动作生成器 (Large Motion Model)"]
  GEN --> TRACK["动作跟踪策略 (Physics Simulator 物理可行性评估)"]
  TRACK -->|"物理可行性奖励"| OPT["联合优化微调 (Physical Plausibility + Instruction Alignment)"]
  TXT --> VER["对齐验证模块 (Alignment Verification)"]
  GEN --> VER
  VER -->|"语义保真约束"| OPT
  OPT --> GEN
  GEN --> REAL["真实人形机器人平台部署"]
```

## 源码运行时序图

**不适用。** 经核查 [BeingBeyond/RLPF](https://github.com/BeingBeyond/RLPF)（`main` 分支，共 64 个文件），仓库仅包含 `README.md` 与 `docs/` 下的静态项目主页资源（`docs/index.html`、CSS/JS、配图与动作对比 GIF）；`README.md` 在 `## Code` 节声明“We will release our code soon.”，仓库内尚无文本条件动作生成、物理可行性跟踪评估或对齐验证的可运行源码与脚本入口，无法绘制基于源码的运行时序图。

## 原文边界核对

表 2 的 CMU 跟踪中 RLPF-MA 在 IsaacGym 为 0.95、MuJoCo 为 0.75；RLPF-TA 在两者分别为 0.97 和 0.61。

属于低层仿真跟踪，不能替代文本到动作质量指标或硬件测试；论文声明泛化受冻结跟踪器约束。

## 工程实践

1. 从官方 GitHub/Gitee 组织检索 `RLPF` 仓库并核对 README 许可与依赖。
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

- [固定一手资料核对](../../sources/sites/rank500-20261212-539.md)

- [RLPF 源码归档](../../sources/repos/rlpf.md)（<https://github.com/BeingBeyond/RLPF>）

- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)

## 推荐继续阅读

- [智在无界 官方组织](https://github.com/BeingBeyond)
