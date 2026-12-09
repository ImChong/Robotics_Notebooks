---
type: concept
tags: [joint-module, dimension-chain, tolerance-analysis, bearing, structure-design, wechat]
status: complete
updated: 2026-12-09
original:
  - ../../sources/blogs/wechat_zane_hub_joint_module_tolerance_stack_2026-12-09.md
related:
  - ./joint-module-self-development-workflow.md
  - ./joint-module-shaft-thermal-expansion.md
  - ./structure-tolerance-simulation-toolchain.md
sources:
  - ../../sources/blogs/wechat_zane_hub_joint_module_tolerance_stack_2026-12-09.md
summary: "以输出游隙、径向跳动和角度误差为封闭环，区分极值和统计尺寸链，复算非对称轴承公差算例，并把热态、测量和垫片选配纳入关节装配校核。"
---

# 机器人关节模组尺寸链设计与校核 / Robot Joint Module Tolerance Stack-Up

## 一句话定义

以装配后必须验收的间隙、跳动或角度误差为**封闭环**，沿功能基准追踪零部件的尺寸和几何误差，判断从采购、加工到冷热态运行能否稳定达标。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| RSS | Root Sum of Squares | 方和根；仅在传递模型和输入相关性适用时使用 |
| GD&T | Geometric Dimensioning and Tolerancing | 几何尺寸与公差，用来定义轴线、端面及功能基准 |
| TIR | Total Indicator Reading | 指示表在一次指定扫描中的最大读数减最小读数，不等于单边偏心量 |

## 为什么重要

图纸逐件合格，不保证输出法兰既转得准又不夹死。采购件与结构件要共享同一误差预算；选了高精度减速器，仍需用组件测量隔离装配跳动、传动误差和带载回差。

## 三类封闭环

| 功能输出 | 追踪对象 | 验收要点 |
|---|---|---|
| 轴向间隙或预紧 | 轴肩、轴承与隔套、壳体、端盖、压缩密封件 | 用同一轴向基准闭合有符号长度链；同时给出冷态装配和热态工作判据 |
| 径向跳动 | 轴承、止口、法兰轴线与端面、装配偏移 | 在规定轴线和截面上建立矢量或三维模型；检验应指定基准与测量位置 |
| 输出角度误差 | 减速器、扭转柔度、编码器安装与连接 | 分开定义回差、传动误差和重复定位；转向、载荷、温度与测量方法需一并记录 |

对同一旋转中心半径上的**等效切向位移**，小角度近似是 θ ≈ δ/r。径向平移、回转跳动、倾斜或编码器偏心，不能直接写成同一个输出角回差；须先用实际几何或传感器模型投影。若要把关节角误差分配到末端位置，可按工作姿态的雅可比把局部扰动映射到任务坐标，并核对不同载荷与方向。

## 流程总览

```mermaid
flowchart TD
    Req["规定功能输出、姿态、载荷与验收温度"] --> Ref["按轴向、径向和角度建立基准与误差路径"]
    Ref --> Input["输入采购件规格、标注偏差和实测工艺分布"]
    Input --> Worst["计算有符号最坏区间"]
    Input --> Stats["满足统计条件时计算分布和预计良率"]
    Worst --> Judge{"满足功能预算？"}
    Stats --> Judge
    Judge -->|"否"| Rev["改结构或增加可测量的补偿环"]
    Rev --> Ref
    Judge -->|"是"| Measure["装配后验证冷态、热态及带载输出"]
    Measure --> Update["用验收数据更新输入和工艺控制"]
    Update --> Input
```

## 极值、统计与复算

- **极值法**：封闭环写成带符号的尺寸和。增环的下限与减环的上限求最小端点，反之求最大端点。在图纸偏差、装配状态及明确的模型边界内校核全互换；不代表未建模的热、弹性或几何量也有保证。
- **统计法**：优先用量产实测的均值、标准差及协方差。线性模型中，输出方差为灵敏度向量与协方差矩阵的二次型；各项不相关才化为方差相加。只有公差带按相同统计覆盖约定、工艺稳定且分布假设得到检验时，才可用公差带的 RSS 作近似。环数多不是单独的选用条件。
- **原文算例**：公称轴向间隙为 0，轴承是减环且宽度偏差为 −0.36 至 −0.12 mm，因此它对间隙的增量是 **+0.12 至 +0.36 mm**。其他四环合成 ±0.148 mm，极值区间为 **−0.028 至 0.508 mm**，全宽 **0.536 mm**、中心 **+0.240 mm**。同覆盖约定下的 RSS 全宽约 **0.284 mm**；它仍宽于 0.05–0.15 mm 目标的 0.100 mm 全宽，且不能消除中心偏移。轴承输入只是作者示例，不用于采购或预紧规格。

## 工程实践

1. **把选配当作可验收工序**：明确补偿件厚度变化对封闭环的方向和灵敏度，用实测的未补偿输出确定可用厚度组合；检查量具分辨率、厚度自身公差、剩余步差和锁紧后漂移，并重测。若结构改变密封路径，另做密封验收；不能拿原文中的垫片范围直接下单。
2. **预紧单列**：向供应商核对所用轴承安装配合、载荷、润滑及预紧窗口。常温几何间隙不等于实际工作游隙；冷启动、稳态温差、壳体与轴系差胀及装配配合可分别改变读数。预紧不能仅按名义几何尺寸判断。
3. **保留可复测数据**：分别记录轴向窜动、径向跳动和已定义载荷下的角回差。批次、装配预紧或锁紧条件、温度、测试扭矩及测量可重复性应随结果归档。用数据判断某条链该收紧、补偿还是改结构。

## 局限与风险

这是一篇工程博客，不是通用设计标准。文中示例的配合等级、厚度和间隙不等于任一型号的合格阈值。文章未附可运行代码、产品图纸或整机验证数据，因此不绘制源码运行时序图。

## 关联页面

- [关节模组自研流程](joint-module-self-development-workflow.md)：把功能预算放进需求、试制与验证的阶段门。
- [关节模组轴的径向热膨胀校核](joint-module-shaft-thermal-expansion.md)：补上差胀和工作游隙变化。
- [机器人结构公差仿真工具链](structure-tolerance-simulation-toolchain.md)：一维链不足时再升级到三维建模和实测回填。

## 参考来源

- [Zane Hub：机器人关节模组的尺寸链应该如何设计计算？](../../sources/blogs/wechat_zane_hub_joint_module_tolerance_stack_2026-12-09.md)

## 推荐继续阅读

- [GB/T 5847—2004《尺寸链 计算方法》](https://openstd.samr.gov.cn/bzgk/std/newGbInfo?hcno=5C93AF02031B62D6ADB3FAA980C56252)
- [GB/T 40731—2021《精密减速器回差测试与评价方法》](https://openstd.samr.gov.cn/bzgk/std/newGbInfo?hcno=2973EFABD02957C517AF4D0E515086FC)
- [SKF：选择轴承内部游隙或预紧](https://www.skf.com/be/fr/products/rolling-bearings/principles-of-rolling-bearing-selection/bearing-selection-process/bearing-execution/selecting-internal-clearance-or-preload)
