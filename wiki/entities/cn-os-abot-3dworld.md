---
type: entity
tags: [repo, china-embodied-opensource, open-source, project]
status: complete
updated: 2026-12-12
related:
  - ../overview/china-domestic-embodied-opensource-76-companies-technology-map.md
  - ../entities/humanoid-motion-intelligence.md
  - ../queries/china-domestic-opensource-424-coverage.md
original: ../../sources/repos/rank500-20261212-467.md
sources:
  - ../../sources/repos/rank500-20261212-467.md
  - ../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md
  - ../../sources/repos/abot-3dworld.md
summary: "阿里高德发布的多模态世界生成项目；当前公开核对的是主页和 Studio 入口，未取得生成器源码。"
institutions:
  - alibaba
---

# ABot-3DWorld

## 一句话定义

ABot-3DWorld 是高德 AMAP CV Lab 的多模态可探索世界生成项目；可核实的仓库内容是静态项目主页，不是生成器代码。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| SDK | Software Development Kit | 真机控制与状态读取接口 |
| RL | Reinforcement Learning | 强化学习训练与策略优化 |
| VLA | Vision-Language-Action | 视觉–语言–动作统一策略 |
| Sim2Real | Simulation to Real | 仿真策略迁移真机 |
| URDF | Unified Robot Description Format | 机器人描述与仿真资产 |

## 为什么重要

- 收录于 [国内具身智能开源全景（76 家 · 424 项）](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md) 的 **第四层** 分组。
- 与 [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md) 同源策展；本页为 **独立详情节点**，便于从公司清单跳到机制与入口说明。

## 核心原理

| 字段 | 内容 |
|------|------|
| 机构 | 阿里巴巴 |
| 类别 | 世界模型 |
| 官方组织 | https://github.com/amap-cvlab、https://github.com/alibaba-damo-academy |

```mermaid
flowchart LR
  ORG["阿里巴巴 / amap-cvlab<br/>(国内开源全景 第四层)"] --> REPO["ABot-3DWorld 仓库<br/>(静态项目主页 + 外部 Studio 入口)"]
  REPO --> REL["关联知识主线<br/>生成式世界模型 · 视觉表征学习"]
```

## 源码运行时序图

**不适用。** 经核查 [amap-cvlab/ABot-3DWorld](https://github.com/amap-cvlab/ABot-3DWorld)（`main` 分支，共 20 个文件），仓库仅包含 `.gitignore`、`index.html`、`css/style.css`、`js/main.js` 及 `assets/imgs/`、`assets/video/demo.mp4` 等静态项目主页资源（页面提供 Tech Report 与 `https://abot-world.amap.com/plaza` Studio 外部入口）；仓库内不包含 3D 世界模型推理/训练源码、Spatial Generative Primitive (SGP) 实现或可执行脚本入口，无法绘制基于源码的运行时序图。

## 原文边界核对

固定提交的公开入口是静态项目页，页面导向外部 Studio 和技术报告。

主页代码公开不等于 3D 生成推理和训练实现已发布。

## 工程实践

1. 从官方 GitHub/Gitee 组织检索 `ABot-3DWorld` 仓库并核对 README 许可与依赖。
2. 对照本库 [424 项覆盖索引](../queries/china-domestic-opensource-424-coverage.md) 查看同公司其它入口是否共用训练/部署链路。
3. 若与既有方法页（如 RL 框架、VLA、SDK）主题相同，优先读关联页中的「开源入口」小节，避免重复维护平行叙事。

## 局限与风险

- 公众号清单为 **策展快照**（2026-09-06）；仓库更名、归档或许可证变化须回官方组织页核实。
- 本轮按固定提交核对公开资料；不将文档示例视为独立复现。

## 关联页面

- [国内具身开源全景技术地图](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)
- [HMI 开源项目主表导读](../queries/hmi-opensource-projects-coverage.md)
- [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md)

- [生成式世界模型](../methods/generative-world-models.md)：了解世界预测与动作生成。
- [视觉表征学习](../methods/visual-representation-learning.md)：对照图像特征与下游视觉任务。

## 参考来源

- [固定一手资料核对](../../sources/repos/rank500-20261212-467.md)

- [ABot-3DWorld 源码归档](../../sources/repos/abot-3dworld.md)（<https://github.com/amap-cvlab/ABot-3DWorld>）

- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)

## 推荐继续阅读

- [阿里巴巴 官方组织](https://github.com/amap-cvlab)
