---
type: comparison
tags: [humanoid, wheeled-robot, biped, locomotion, mobile-manipulation, deployment, safety]
status: complete
updated: 2026-12-31
summary: "比较静稳轮式人形与双足人形的通行、操作包络、能源热负载、故障与交付成本；先用现场硬约束筛方案，再用每合格件用时和成本做同工位验收。"
original:
  - ../../sources/blogs/wechat_zane_hub_wheeled_vs_biped_deployment_2026-12-06.md
related:
  - ../concepts/wheeled-robot-terrain-traversability.md
  - ../concepts/wheel-legged-biped.md
  - ../tasks/loco-manipulation.md
  - ../queries/humanoid-hardware-selection.md
---

# 轮式与双足人形机器人部署选型 / Deploying Wheeled vs. Bipedal Humanoids

## 一句话定义

在同一工作流下比较静态稳定的轮式底盘与双足底盘：若平整通路和末端作业包络都能满足，优先把轮式列为基线；若必须跨越不可改造的地形，再验证双足、轮腿或其他方案，而不是按外观选型。

## 英文缩写速查

| 缩写 | 英文全称 | 本页含义 |
|---|---|---|
| DoF | Degrees of Freedom | 区分底盘瞬时速度输入、位姿坐标和关节自由度 |
| ZMP | Zero Moment Point | 一类足式稳定分析中的零力矩点 |
| STO | Safe Torque Off | 防止驱动器产生转矩的功能，不等于整机保证保持站立 |
| TCO | Total Cost of Ownership | 生命周期总成本，包括部署、运维与停机 |

## 为什么重要

采购买的是给定班次的有效产出，不是关节数或演示动作。在能开到工位后，仍需验证空载与满载的末端可达性、定位与稳定性，以及故障能否在约定时间内恢复。场地可改造时，坡道、工位高度调整或产线对接也应进入同一比较。

## 核心原理

| 维度 | 静稳轮式人形 | 双足人形 | 比较时固定的条件 |
|---|---|---|---|
| 接触与通行 | 轮–地滚动；差速平面位姿用三个坐标，但无侧滑模型只允许纵向与转向两个瞬时速度输入。全向或舵轮另有自身约束 | 足底接触切换，规划落脚并处理摩擦、冲击与支撑载荷 | 路面、接缝、门槛、坡度、净宽与载荷 |
| 作业包络 | 升降立柱或躯干补高度；前伸持重、制动及坡面会吃掉稳定裕度 | 可调身体高度、姿态和步位，但受关节限位、接触可行性与平衡约束 | 工具、目标姿态、最大伸展、负载质心与最大作业力 |
| 能源与热 | 平地牵引可用滚阻做一阶估算，不包括手臂、算力与整机电损 | 要测步态、支撑与关节损耗；机械功、回馈与电池端读数不同 | 相同节拍、温度、载荷和充电策略，记录电池端能量和降额 |
| 故障与服务 | 急停后仍要验证坡道滑移、碰撞、负载跌落与倾覆 | 需单独评估失稳、断电、载荷脱落与恢复占用空间 | 风险评估、故障记录、恢复时间与复机权限 |
| 成本与定价 | 少了腿部模组，仍须计入轮组、立柱、传感、对接与改造 | 计入腿部驱动、感知、控制验证、维护标定和安全防护 | 同一规模、服务口径、备件及停机假设；BOM 不等于报价 |

平地定高、忽略角动量变化的线性倒立摆近似可用 `x_ZMP = x_COM − z_COM · a_COM / g` 辅助解释支撑约束，不能替代多接触、非平地或大扰动下的验证。轮式也不能只看重心高度：静止平地时质心投影需在支撑区域内，实际制动、前伸持重和外力还会改变边缘的倾覆裕度。

## 工程实践

```mermaid
flowchart TD
  A["定义任务：路线、载荷、末端姿态、班次节拍"] --> B{"通路可由静稳轮式通过或改造？"}
  B -->|可| C["轮式作为基线：验证接近、作业包络和满载稳定"]
  B -->|不可| D["比较双足、轮腿及其他构型：验证接触和通过性"]
  C --> E["逐项验收：作业成功、异常恢复、能耗和热降额"]
  D --> E
  E --> F["按合格件产出、能耗和生命周期成本选型"]
```

- **先划不能妥协的线。** 记录满载时的最窄通道、门槛、坡道、转角和对接公差；用相同工具与物料核对末端姿态。例：若仓库任务只是在平整动线上向固定高度料台上料，先测轮式对接和连续节拍；只有台阶无法消除且属于必经路段，才把跨阶能力列成硬门槛。
- **分开验收作业和恢复。** 用同批物料记录成功率、每合格件用时与 Wh/合格件、连续作业温升和人工介入次数。在受控条件下记录保护停机、人工恢复及恢复后复机范围；把停机、备件与场地改造纳入 TCO。
- **标准先做适用性判定。** ISO/CD 25785-1 在 ISO 目录中仍是制定中的委员会草案，面向需要主动维持稳定的工业移动机器人，不单以轮或腿划界。ISO 3691-4:2023 面向无人驾驶工业车辆及系统，不能凭底盘属轮式就推定整机合规。

## 局限与风险

- 两轮自平衡轮腿不属于这里的静稳轮式基线；轮腿混合也要分别验证滚动、踏步及切换，不能从两种单模式推断组合可靠性。
- 作者给出的市场占比、价格、BOM 比例和续航范围未作为已验证指标。也未据此推断哪类机器人必然更安全、具有更低故障率或可用同一公式预测整机功耗。
- Agility Robotics 与 GXO 已公开 Digit 双足仓储商业协议，这说明构型与行业不是一一对应。单点公告不证明跨仓库可复制，更不是与轮式的同工位对照试验。

## 关联页面

- [轮式移动机器人通过性](../concepts/wheeled-robot-terrain-traversability.md)：拆开坡道、台阶与横沟的判据。
- [轮腿双足](../concepts/wheel-legged-biped.md)：识别会主动平衡的滚动底盘。
- [移动操作](../tasks/loco-manipulation.md)：理解移动和操作何时耦合。
- [人形硬件选型](../queries/humanoid-hardware-selection.md)：衔接具体平台选型。
- [国内外具身智能机器人进厂技术路线与场景差异对照](./factory-embodied-robot-routes-cn-vs-overseas.md)：将构型取舍放入中外产线 KPI、回收期与合规框架中对照。

## 参考来源

- [Zane Hub 原文及核对记录](../../sources/blogs/wechat_zane_hub_wheeled_vs_biped_deployment_2026-12-06.md)
- [Modern Robotics：Wheeled Mobile Robots](https://modernrobotics.northwestern.edu/nu-gm-book-resource/13-1-wheeled-mobile-robots/)
- [ISO/CD 25785-1 官方目录](https://www.iso.org/standard/91469.html)；[ISO 3691-4:2023 官方目录](https://www.iso.org/standard/83545.html)
- [Agility Robotics：GXO 商业部署协议公告](https://www.agilityrobotics.com/content/gxo-signs-industry-first-multi-year-agreement-with-agility-robotics)

## 推荐继续阅读

先读[轮式移动机器人通过性](../concepts/wheeled-robot-terrain-traversability.md)，再按[人形硬件选型](../queries/humanoid-hardware-selection.md)的维度向候选平台索取同工况数据。
