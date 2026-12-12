---
type: entity
tags:
  - paper
  - simulation
  - physics-engine
  - sim2real
status: complete
updated: 2026-10-06
venue: "ICRA 2015"
related:
  - ../comparisons/sim2real-four-routes-identifiability.md
  - ../overview/freedof-sim2real-44-papers-technology-map.md
  - ../concepts/sim2real.md
original:
  - ../../sources/papers/freedof_sim2real_20_erez-simulation-tools-comparison-icra-2015.md
sources:
  - ../../sources/papers/freedof_sim2real_20_erez-simulation-tools-comparison-icra-2015.md
  - ../../sources/papers/freedof_sim2real_44_catalog.md
  - ../../sources/blogs/wechat_freedof_sim2real_four_routes_dr_to_residual_2026-08-23.md
summary: "横比主流物理引擎的速度–精度权衡，说明引擎选择本身影响 Sim2Real。"
---

# Simulation tools for model-based robotics: comparison of Bullet, Havok, MuJoCo, ODE and PhysX

**Simulation tools for model-based robotics: comparison of Bullet, Havok, MuJoCo, ODE and PhysX**（ICRA 2015）收录于 [自由度FreeDof · Sim2Real 四条路线梳理](../../sources/blogs/wechat_freedof_sim2real_four_routes_dr_to_residual_2026-08-23.md) 参考文献 **[20/44]**，归类 **域随机化**。

## 一句话定义

横比主流物理引擎的速度–精度权衡，说明引擎选择本身影响 Sim2Real。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| ODE | Open Dynamics Engine | 开源动力学引擎 |
| PhysX | NVIDIA PhysX | 商业物理引擎 |
| Sim2Real | Simulation to Real | 仿真到真机 |

## 为什么重要

- 支撑文内「gap 出在引擎本身」论点。
- 在 [44 篇技术地图](../overview/freedof-sim2real-44-papers-technology-map.md) 与 [四条路线对比](../comparisons/sim2real-four-routes-identifiability.md) 中作为 **域随机化** 节点。
- 开源结论：**不适用**（步骤 2.5，2026-09-20）。

## 核心机制

| 项 | 内容 |
|----|------|
| **出处** | ICRA 2015 |
| **文内章节** | 域随机化 |
| **要点** | 统一任务下 benchmark 多引擎接触与积分行为差异。 |
| **开源** | **不适用** |

### 方法流程图

```mermaid
flowchart LR
    A["统一机器人动力学与接触基准任务"] --> B["多引擎评测 (Bullet/Havok/MuJoCo/ODE/PhysX)"]
    B --> C["对比接触求解、积分稳定性与计算速度"]
    C --> D["评估引擎选择对 Sim2Real 迁移的固有影响"]
```

## 源码运行时序图

**不适用（不适用）** — 经典文献或策展资源，无可运行官方代码仓。


## 实验与评测

- 四个基准分别是平面多关节链、人形机器人、抓持和胶囊堆；统一模型接口后各自扫描不同步长。图 3 的一致性误差比较不同步长回放，不是相对真机的误差。
- ODE 在胶囊堆的裸 CPU 更新速度占优；平面链的精度–速度权衡中，作者的 MuJoCo RK 更有优势。带接触场景不一定受益于高阶积分。
- 抓持稳定性衡量物体全程不掉落的最大允许步长，而非单步速度；抓持无法维持时一致性曲线本身会中断。

## 工程实践

固定关节约束和接触几何，沿步长扫描，分别比较实时倍数和轨迹差异。再用具体部署任务的接触、约束密度和周期重测，不能照搬历史引擎排序。

## 局限与风险

没有跨全部算例的实机真值。步长收敛表示仿真器自洽，不等于准确反映真实物理。作者参与 MuJoCo 开发，当年的引擎关节坐标实现及 CPU 流水线也不等于今天的配置。

## 与其他工作对比

| 维度 | 读法 |
|------|------|
| **文内路线** | 归类 **域随机化**；同路线其他节点见 [44 篇技术地图](../overview/freedof-sim2real-44-papers-technology-map.md) 与 [四条路线对比](../comparisons/sim2real-four-routes-identifiability.md) |
| **横比口径** | 结论绑定 2015 年的引擎版本与 CPU 硬件；速度结论不能照搬到今天的 GPU 并行训练栈。 |
| **开源状态** | **不适用** — 部署 / 复现前以项目页或原文 Code availability 为准 |

## 结论

**换引擎有时比调参更有效；PolySim 类多引擎训练有明确动机。**

1. 文内角色：域随机化 路线上的参考节点，非重复 arXiv 页面。
2. 机制要点：统一任务下 benchmark 多引擎接触与积分行为差异。…
3. 部署/复现前请对照原文与项目页，勿直接外推公众号数字。

## 关联页面

- [Sim2Real 四条路线（可辨识性）](../comparisons/sim2real-four-routes-identifiability.md)
- [44 篇技术地图](../overview/freedof-sim2real-44-papers-technology-map.md)
- [Sim2Real](../concepts/sim2real.md)
- [Robot Simulation Integration · 机器人仿真环境集成](../methods/robot-simulation-integration.md)：该文在统一机器人任务下横向评测 Bullet、Havok、MuJoCo、ODE 与 PhysX 的接触与积分表现，为搭建仿真环境时的物理引擎选型提供实证参考。
- [Sim-to-Real Transfer Workflow · Sim2Real 迁移工作流](../methods/sim2real-transfer-workflow.md)：该文揭示了不同物理引擎在速度与数值精度间的权衡差异，说明底层仿真器特性是影响 Sim2Real 迁移误差的重要来源之一。

## 参考来源

- [freedof_sim2real_20_erez-simulation-tools-comparison-icra-2015.md](../../sources/papers/freedof_sim2real_20_erez-simulation-tools-comparison-icra-2015.md)
- [wechat_freedof_sim2real_four_routes_dr_to_residual_2026-08-23.md](../../sources/blogs/wechat_freedof_sim2real_four_routes_dr_to_residual_2026-08-23.md)
- [freedof_sim2real_44_catalog.md](../../sources/papers/freedof_sim2real_44_catalog.md)

## 推荐继续阅读

- [44 篇 Sim2Real 技术地图](../overview/freedof-sim2real-44-papers-technology-map.md)
