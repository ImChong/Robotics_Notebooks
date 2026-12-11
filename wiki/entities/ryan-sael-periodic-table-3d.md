---
type: entity
project_id: ryan-sael-periodic-table-3d
project: https://sael.net/periodic-table/
tags: [ryan-sael, education, visualization, webgl, xr]
status: complete
updated: 2026-12-11
summary: "Ryan Sael 的 3D 周期表把 118 种元素编码成可比较的柱体，点击后展开电子排布与轨道示意；适合作为工程科普页面交互参考。"
original:
  - ../../sources/sites/ryan-sael-periodic-table-3d.md
sources:
  - ../../sources/sites/ryan-sael-periodic-table-3d.md
related:
  - ../methods/engineering-simulation-workflow.md
  - ../methods/robot-simulation-integration.md
  - ./ohmwork.md
  - ./robot-viewer.md
---
# The Periodic Table in 3D · Ryan Sael 交互式三维周期表

## 一句话定义

**The Periodic Table in 3D** 是 Ryan Sael 的浏览器交互作品：在周期表格位上比较物性，再选中一个元素观察原子与电子排布的可视化。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| WebGL | Web Graphics Library | 浏览器的三维渲染接口 |
| XR | Extended Reality | 头显等扩展现实体验 |
| AR | Augmented Reality | 支持的设备上可尝试的现实空间叠加视图 |
| UI | User Interface | 选择属性、交互点选与显示解释的界面 |

## 为什么重要

先看全局趋势，再选单项观察结构，比让读者同时阅读密集标签更清楚。对机器人知识页，可借鉴“总览与部件详情”联动，但不能用动画代替 [工程仿真工作流](../methods/engineering-simulation-workflow.md) 的求解、标定与验证。

## 核心原理

- 页面按周期表位置组织 118 种元素。切换电离能、原子半径、熔点等属性时，柱高表达选中量而非原子质量的统一尺度；不同指标应结合单位、比例尺和缺失数据一起看。
- 点选元素展开原子核、电子排布和轨道示意，用以辅助理解，不是电子沿轨道运动的录像，也不是从头求解多电子量子态。
- 作者的 [Explainers 目录](https://sael.net/explainers/) 汇总其他作品。[Prism Room](https://sael.net/prism-room/) 用光路、棱镜和屏展示分光；[Bike Brake Lab](https://sael.net/bike-brake/) 用路面和制动条件呈现制动距离与转向的差别；[A Nation of Robots](https://sael.net/robots/) 是工厂扩产题材的游戏，不是机器人产线的数字孪生。

```mermaid
flowchart LR
    A["元素记录与周期表格位"] --> B["选择物性与单位"]
    B --> C["柱高映射和颜色提示"]
    C --> D["选取一个元素"]
    D --> E["查看数据与原子示意"]
```

## 工程实践

页面实际交付的模块使用 Three.js 的 WebGL 渲染器、指针射线选取及 XR 支持判断；静态检查确认数据表含 118 个、不重复的元素符号。下面是所见前端的交互顺序，不把它描述成可复用的开源 SDK。

### 源码运行时序图

```mermaid
sequenceDiagram
    participant U as 读者
    participant P as 周期表前端
    participant R as Three.js 渲染层
    U->>P: 选择物性
    P->>P: 将有效数值映射为柱高
    P->>R: 更新元素柱体表现
    U->>P: 点选元素
    P->>R: 从视图坐标命中三维对象
    R-->>P: 返回命中项
    P-->>U: 展开该元素说明与原子示意
```

对 [机器人仿真环境集成](../methods/robot-simulation-integration.md) 里的展示页，可借鉴图例、逐层展现和移动端降级；若要评估控制或接触，则另用可验证的仿真配置，不把渲染成功当成物理验证。

## 局限与风险

作者把系列说明为简化模型，明确可能有遗漏和错误。数据中的空缺不应按数值零解释，定量引用物性应再查权威数据表及温压条件。当前未核实作品源码或演示资产的公开许可；未在浏览器或头显实测交互，不据此保证设备兼容。

## 关联页面

- [工程仿真工作流](../methods/engineering-simulation-workflow.md) · [机器人仿真环境集成](../methods/robot-simulation-integration.md)
- [Ohmwork](ohmwork.md)：有交互的工程科普示例。
- [robot-viewer](robot-viewer.md)：机器人描述的浏览器可视化对照。

## 参考来源

- [作者周期表、Explainers 与前端核对](../../sources/sites/ryan-sael-periodic-table-3d.md)

## 推荐继续阅读

- [Ryan Sael：Explainers 原始目录](https://sael.net/explainers/)
