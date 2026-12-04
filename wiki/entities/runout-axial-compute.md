---
type: entity
project_id: runout-axial-compute
project: https://github.com/Axial-Compute/runout
code: https://github.com/Axial-Compute/runout
status: complete
updated: 2026-12-04
tags: [open-source, cad, collision, gpu, mujoco, mesh]
summary: "Axial Compute 的 CAD 装配几何验收库，用三角网格检查间隙、碰撞、拆装路径与壁厚，并可把指定网格接入 MuJoCo Warp 接触路径。"
original:
  - ../../sources/repos/runout-axial-compute.md
sources:
  - ../../sources/repos/runout-axial-compute.md
related:
  - ../methods/parametric-cad-workflow.md
  - ../methods/robot-simulation-integration.md
  - ../methods/engineering-simulation-workflow.md
---

# runout：CAD 装配几何验收与仿真接触 | CAD Assembly Verification and MuJoCo Warp Contact

## 一句话定义

输入带装配位姿的零件三角网格，测量最近距离、检查拆装路径和局部厚度，并可把指定网格对的接触计算接入 MuJoCo Warp。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| CAD | Computer-Aided Design | 机械设计与装配模型 |
| BVH | Bounding Volume Hierarchy | 用层级包围体缩小三角形搜索范围 |
| FP64 | 64-bit Floating Point | 双精度浮点数 |
| STEP | Standard for the Exchange of Product Model Data | 可选读取的 CAD 交换格式 |

## 为什么重要

Axial Compute 于 2026-12-03 发布 Apache-2.0 的 v0.1.0。装配能否拆出取决于整条路径，而不是几个静态采样位姿；网格看起来完整也不能代替最小间隙或壁厚检查。runout 将这些条件变为可作为流水线验收的数值、见证点和退出状态。

## 核心机制与流程

```mermaid
flowchart LR
    A["输入零件网格和刚体变换"] --> B["构建或复用 BVH"]
    B --> C["成对间隙和干涉"]
    B --> D["连续平移撤出或离散位姿扫掠"]
    B --> E["向内射线与材料内部确认"]
    C --> F["距离、见证点与可选干涉体积"]
    D --> G["路径或装配顺序是否通过"]
    E --> H["局部薄壁位置"]
```

- 连续扫掠验证指定的线性撤出；不能把离散位姿扫掠或一条通过的路径当作任意六自由度路径的求解结果。
- 干涉体积和导出走可选布尔网格后端，双精度距离并不要求安装该后端；STEP 读取同样有独立依赖。
- 接触桥针对 **MuJoCo Warp ≥4.0**。它使用指定网格对生成接触，不自动补齐材质、质量、摩擦或执行器模型。

### 源码运行时序（单对间隙 CLI）

```mermaid
sequenceDiagram
    participant U as CLI 调用
    participant C as runout.cli
    participant B as GpuBvhPart
    participant D as pair_distance_gpu
    U->>C: pair 和网格路径、偏移、间隙阈值
    C->>B: 读取并构建零件网格及层级结构
    C->>D: 提交零件对和查询参数
    D-->>C: 返回距离边界和穿透字段
    C->>C: 比对间隙阈值并形成见证点
    C-->>U: JSON 与退出状态
```

## 工程实践

在 v0.1.0 固定提交上，本次 CPU 的 NumPy 路径通过 FP64 自检；相隔 3 mm 的合成三角形返回 3 mm，上下界相同。设置 4 mm 最小间隙时返回退出码 1。没有运行 GPU、体积布尔、仿真接触或硬件；不能据此推断实际零件公差和速度。

生产中应把坐标系和单位、封闭网格、三角化公差、精度预设、后端分别记录，再用已知间隙及近零间隙样件做对照。CAD 检查、仿真实际接触与硬件装配应分开验收。

## 局限与风险

几何计算针对离散三角网格，不等于原参数曲面的无误差测量。网格缺陷、制造误差、结构变形和接触材料不在简单间隙查询范围。官方发布代码采用 Apache-2.0，第三方运行时依赖遵循各自许可证。

## 关联页面

- [参数化 CAD 工作流](../methods/parametric-cad-workflow.md)
- [机器人仿真集成](../methods/robot-simulation-integration.md)
- [工程仿真工作流](../methods/engineering-simulation-workflow.md)

## 参考来源

- [固定版本源码与本地验证归档](../../sources/repos/runout-axial-compute.md)

## 推荐继续阅读

- [官方 v0.1.0 发布](https://github.com/Axial-Compute/runout/releases/tag/v0.1.0)
