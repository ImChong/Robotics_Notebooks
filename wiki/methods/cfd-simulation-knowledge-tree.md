---
type: method
tags: [cfd, simulation, engineering, validation, thermal, numerical-methods]
status: complete
updated: 2026-12-28
summary: "WAC CFD 知识树从物理目标到计算域、网格、模型及求解，再通过解析解、经验关系和实验独立验证，形成持续迭代的工程闭环。"
original: ../../sources/blogs/wac-cfd-knowledge-tree-2026-10-20.md
sources:
  - ../../sources/blogs/wac-cfd-knowledge-tree-2026-10-20.md
related:
  - ./engineering-simulation-workflow.md
  - ./two-phase-cfd-volume-of-fluid.md
  - ../concepts/humanoid-whole-body-thermal-management.md
  - ../entities/hnuvv-openfoam-cfd-codexskill.md
---

# CFD 仿真知识树：从物理根基到工程验证

## 一句话定义

可信 CFD 是将真实流动映射为守恒方程和离散模型、再通过独立参考与实验验证的工程闭环，不是生成漂亮流线图。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| CFD | Computational Fluid Dynamics | 计算流体力学 |
| FVM | Finite Volume Method | 有限体积法 |
| RANS | Reynolds-Averaged Navier–Stokes | 雷诺平均流动 |
| SST | Shear Stress Transport | 剪切应力输运湍流模型 |
| QoI | Quantity of Interest | 工程关注的量 |
| BC | Boundary Condition | 边界条件 |

## 为什么重要

网格和求解器只计算已构建的模型，不会自动检查模型是否符合实际。先明确压降、温度或功耗等工程目标，再用独立基准校验，才能可信地修改冷却通道、散热风路或液压系统。

## 主要技术路线（核心机制）

| 阶段 | 输出与必查事项 |
|---|---|
| 1 物理目标 | 确定待测压差、流量、力或热功率 |
| 2 工程草图 | 控制体、物质和能量输入输出、边界 |
| 3 物理机制 | 识别压差驱动、粘性、湍流等 |
| 4 数学模型 | 连续性、Navier–Stokes、必要能量方程 |
| 5A/5B 几何和网格 | 分离流体与固体域、加密近壁区域，至少三档网格 |
| 6 物性与边界 | 温度、粘度、入口/出口、无滑移、初态 |
| 7 物理闭合 | 根据流态选择层流、RANS等，不盲选 |
| 8 数值方法 | 控制体守恒离散、压速耦合、时空精度 |
| 9 求解与收敛 | 残差、质量平衡、压降及关注量共同稳定 |
| 10 可视化 | 速度矢量、压强、剖面与热场；解释而非验收 |
| 11 独立验证与优化 | 解析参考、经验关联、实验、回查修订 |

```mermaid
flowchart TD
  A["物理目标与控制体"] --> B["机制和守恒方程"]
  B --> C["几何及三档网格"]
  C --> D["物性、边界和物理闭合"]
  D --> E["离散、求解和收敛监控"]
  E --> F["可视化和工程量"]
  F --> G["解析参考、经验式和独立实验"]
  G --> H["工程决策"]
  G -->|不一致| A
  G -->|离散误差| C
```

不可压缩连续性为 div u=0；动量包含瞬态、对流、压力梯度及黏性扩散。有限体积在各控制体积分局部守恒方程；若热管理需另加能量方程与固体导热，不能套用等温算例。

## 工程实践

### 圆管算例（复算而非 CFD）

等温牛顿水，ρ=998.2kg/m³、μ=0.001002Pa·s，L=0.4m。平均速度 U=4Q/(πD²)，Re=ρUD/μ，全发展压降 Δp=f(L/D)ρU²/2；层流 f=64/Re，光滑湍流示例 f≈0.3164Re^-0.25。

| 工况 | 层流 | 湍流 |
|---|---:|---:|
| 直径 | 3mm | 8mm |
| 流量 | 0.1L/min | 10L/min |
| 平均速度 | 0.236m/s | 3.316m/s |
| Re | 705 | 26425 |
| 压降 | 336Pa | 6.81kPa |

由上述公式独立复算，与作者示例一致；不代表 CFD 求解结果或实验实测。层流入口发展长度约106mm，均匀入口与全发展入口是不同基准。湍流的 Blasius 适用于限定光滑管范围（不是所有粗糙管或复杂流动）。

### 机器人散热应用（工程迁移建议）

以计算模块散热或冷却液路为例，先从任务谱取得功耗及发热、入口流量和环境温度，明确出口温升、热点及泵功的验收目标。建立流体/固体热耦合及接触热阻，分别验证热源、边界输运；网格细化后比较热点和压降，以热电偶/流量计/压差计独立测量。不要直接使用该水管教学示例数值作为整机散热设计。

## 局限与风险

- 收敛残差低、求解结束并不等于结果正确；网格收敛是数值验证，独立实验主要评估物理模型适用性。
- steady RANS 表示稳态统计平均，不直接分辨瞬态湍流结构。近壁 y+ 取决于壁面处理及目标量；不要普遍指定1。
- 原文公开的数字为教学估算，表3真机实验与 CFD 栏均待填；未开放算例及实验数据。文章后续传热、壳管换热和开头提及的多相体系不是已验证的三个完整案例。

## 关联页面

- [通用工程仿真与验证](engineering-simulation-workflow.md)
- [两相 CFD 与 VOF](two-phase-cfd-volume-of-fluid.md)
- [人形机器人整机热管理](../concepts/humanoid-whole-body-thermal-management.md)
- [OpenFOAM CFD 技能](../entities/hnuvv-openfoam-cfd-codexskill.md)

## 参考来源

- [WAC 英文原文核读（Aliyar Javadi，2026-10-20）](../../sources/blogs/wac-cfd-knowledge-tree-2026-10-20.md)

## 推荐继续阅读

- [原文 CFD Knowledge Tree](https://www.world-academies.com/cfd-simulation-steps/)
