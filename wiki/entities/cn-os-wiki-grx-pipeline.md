---
type: entity
tags: [repo, china-embodied-opensource, open-source, project]
status: complete
updated: 2026-12-12
related:
  - ../overview/china-domestic-embodied-opensource-76-companies-technology-map.md
  - ../entities/humanoid-motion-intelligence.md
  - ../queries/china-domestic-opensource-424-coverage.md
original:
  - ../../sources/repos/rank500-20261212-581.md
sources:
  - ../../sources/repos/rank500-20261212-581.md
  - ../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md
  - ../../sources/repos/wiki-grx-pipeline.md
summary: "傅利叶智能 开源项目 Wiki-GRx-Pipeline（部署运行时）：以模型准备、Isaac Gym训练、MuJoCo验证和真机部署四步连接Wiki-GRx-URDF、Wiki-GRx-MJCF、Wiki-GRx-Gym、Wiki-GRx-Mujoco与Wiki-GRx-Deploy，使读者能按同一机器人型号…"
institutions:
  - fourier
---

# Wiki-GRx-Pipeline

## 一句话定义

**Wiki-GRx-Pipeline** 是 [傅利叶智能](https://github.com/FFTAI) 公开的 **部署运行时** 开源项目：以模型准备、Isaac Gym训练、MuJoCo验证和真机部署四步连接Wiki-GRx-URDF、Wiki-GRx-MJCF、Wiki-GRx-Gym、Wiki-GRx-Mujoco与Wiki-GRx-Deploy，使读者能按同一机器人型号检查资产、策略和部署接口。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| SDK | Software Development Kit | 真机控制与状态读取接口 |
| RL | Reinforcement Learning | 强化学习训练与策略优化 |
| VLA | Vision-Language-Action | 视觉–语言–动作统一策略 |
| Sim2Real | Simulation to Real | 仿真策略迁移真机 |
| URDF | Unified Robot Description Format | 机器人描述与仿真资产 |

## 为什么重要

- 收录于 [国内具身智能开源全景（76 家 · 424 项）](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md) 的 **第一层** 分组。
- 与 [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md) 同源策展；本页为 **独立详情节点**，便于从公司清单跳到机制与入口说明。

## 核心原理

官方 FourierN1 README 将模型准备（URDF/MJCF）、Isaac Gym 训练、MuJoCo 验证、真机部署列成四步，四阶段分属不同仓库。

| 字段 | 内容 |
|------|------|
| 机构 | 傅利叶智能 |
| 类别 | 部署运行时 |
| 官方组织 | https://github.com/FFTAI |

### 架构流程图

```mermaid
flowchart LR
  URDF["1. 准备模型: Wiki-GRx-URDF / Wiki-GRx-MJCF (含 FourierN1 分支)"] --> GYM["2. 策略训练: Wiki-GRx-Gym (Isaac Gym 平地行走 RL)"]
  GYM --> MU["3. 仿真验证: Wiki-GRx-Mujoco (MuJoCo 策略验证)"]
  MU --> DEP["4. 真机部署: Wiki-GRx-Deploy (真实 Fourier GRx 机器人)"]
```

## 源码运行时序图

**不适用**：经核查官方仓库 `FFTAI/Wiki-GRx-Pipeline`（已核对 `FourierN1`、`FourierGR2` 与 `gr1` 全部分支），仓内仅包含 `README.md`、`README.en.md`、`README.gitee.md`、`LICENSE`、`.gitignore` 与 `pictures/` 配图，属于总览与导航型索引仓库，**不含任何可运行的训练、仿真或部署源码/入口脚本**。实际可执行代码分布在 README 所链接的下游独立仓库（`Wiki-GRx-URDF`、`Wiki-GRx-MJCF`、`Wiki-GRx-Gym` / `Wiki-GRx-Models`、`Wiki-GRx-Mujoco`、`Wiki-GRx-Deploy`）中。

## 工程实践

1. 从官方 GitHub/Gitee 组织检索 `Wiki-GRx-Pipeline` 仓库并核对 README 许可与依赖。
2. 对照本库 [424 项覆盖索引](../queries/china-domestic-opensource-424-coverage.md) 查看同公司其它入口是否共用训练/部署链路。
3. 若与既有方法页（如 RL 框架、VLA、SDK）主题相同，优先读关联页中的「开源入口」小节，避免重复维护平行叙事。

## 局限与风险

这个入口是指向各阶段的文档，不提供独立的运行入口，也不是一键部署工具。

- 公众号清单为 **策展快照**（2026-09-06）；仓库更名、归档或许可证变化须回官方组织页核实。
- **开源状态**：以仓库 README 与 release 为准（入库日按文章描述归纳，未逐仓 clone 验证）。

## 关联页面

- [国内具身开源全景技术地图](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)
- [HMI 开源项目主表导读](../queries/hmi-opensource-projects-coverage.md)
- [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md)

- [AI 模型推理与服务部署](../methods/ai-model-serving-inference.md)：对照运行时接口、延迟与资源。
- [机器人控制系统架构](../methods/robot-control-architecture.md)：了解策略与执行接口。

## 参考来源

- [固定版本原文核对](../../sources/repos/rank500-20261212-581.md)

- [Wiki-GRx-Pipeline 源码归档](../../sources/repos/wiki-grx-pipeline.md)（<https://github.com/FFTAI/Wiki-GRx-Pipeline>）

- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)

## 推荐继续阅读

- [傅利叶智能 官方组织](https://github.com/FFTAI)
