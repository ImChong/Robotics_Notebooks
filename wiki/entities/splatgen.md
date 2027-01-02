---
type: entity
project_id: splatgen
project: https://splatgen-landing.shehabmekkyb010.workers.dev/
authors: [Shehab Mekky]
tags: [blender, 3dgs, rendering, relighting, asset-pipeline, real2sim, software]
status: complete
updated: 2027-01-02
summary: "SplatGen 5.4.0 是 Blender 场景生成、训练和编辑 3D Gaussian Splatting 的插件，Pro 通过本地 Strata 训练器烘焙材质属性。能做外观与光照编辑，但不是照片到物理仿真资产的完整算法。"
sources:
  - ../../sources/sites/splatgen-guide-5-4.md
original:
  - ../../sources/sites/splatgen-guide-5-4.md
related:
  - ./blender.md
  - ./paper-rcl-2308-04079-3d-gaussian-splatting-for-real-time-radiance-fie.md
  - ../methods/visual-3d-reconstruction.md
  - ../methods/robot-simulation-scene-generation.md
---

# SplatGen · Blender 高斯泼溅训练与编辑

**一手入口：** [作者主页](https://splatgen-landing.shehabmekkyb010.workers.dev/) · [5.4.0 官方手册](https://splatgen-landing.shehabmekkyb010.workers.dev/guide/) · [产品页](https://superhivemarket.com/products/splatgen) · [旧版手册](https://superhivemarket.com/products/splatgen/docs)

## 一句话定义

Shehab Mekky / JELLY FISH STUDIO 的 SplatGen 5.4 把 Blender 静态场景的多视图采集、3DGS 训练、原生高斯对象编辑与跨查看器导出串在一起；Pro 增加 Strata 本地训练和材质属性烘焙。

## 英文缩写速查

| 缩写 | 英文全称 | 意义 |
|---|---|---|
| 3DGS | 3D Gaussian Splatting | 三维高斯表示与渲染 |
| PBR | Physically Based Rendering | 基于物理的材质渲染，不代表动力学物理 |
| PLY | Polygon File Format | 点/属性交换格式 |
| SSIM | Structural Similarity Index Measure | 留出图像结构相似度 |
| PSNR | Peak Signal-to-Noise Ratio | 图像重建质量指标 |
| GLB | Binary glTF | 二进制场景/资产交换格式 |

## 为什么重要

对 [Blender](./blender.md) 资产工作流而言，可把已建好的场景快速转化为适于视觉重放的 splat，并保留按对象、材质编辑和重光照的入口。对机器人 [视觉三维重建](../methods/visual-3d-reconstruction.md) 与 [仿真场景生成](../methods/robot-simulation-scene-generation.md) 任务，价值是外观层的可控编辑和视角一致性，而非生成可信碰撞几何、质量和摩擦。

## 核心机制与流程总览

```mermaid
flowchart LR
  A["Blender 静态场景"] --> B["相机布置与覆盖检查"]
  B --> C["多视图渲染及原始通道"]
  C --> D["COLMAP 数据与点云"]
  D --> E["Pro：Strata 本地训练"]
  D --> F["Standard：外部训练器"]
  E --> G["高斯 + 烘焙材质属性"]
  F --> H["普通高斯（原光照部分保留）"]
  G --> I["Blender 原生编辑/重光照"]
  H --> I
  I --> J["完整属性 PLY"]
  I --> K["烘焙外观的查看器格式"]
```

1. 相机可按室内、室外、对象或受限空间布置，并检查覆盖不足/冗余。默认统一 35 mm、1600×900。
2. 生成线性渲染数据，作者列出最终色、基础色、法线、深度、粗糙度、金属度、物体 ID、材质 ID 八种通道。关闭景深和运动模糊等会破坏训练对应关系的效果。
3. Pro 将材质属性写入高斯；Standard 可外部训练、导入和编辑。普通外部 splat 不带完整材质属性，不能完全消除烘焙光照。
4. 编辑副本不覆盖原始训练文件；使用原生高斯与材质节点控制外观。专用 Editor 面板尚待发布。
5. 导出选 Keep Everything 或 Bake for Viewers。后者把外观烘焙为 PLY、Compressed PLY、SOG、SPZ、SPLAT、KSPLAT、GLB 之一供 SuperSplat 等查看器使用；格式与属性支持不同。

## 关键结果与条件

作者主页的 barbershop 对照在 RTX 5070 Ti 上运行，124 张图的 Strata 训练约 4 分钟、峰值显存低于 3 GB，**不含前置渲染**。同图、同硬件，但 Strata 4.2.0、LichtFeld Studio 0.5.4、Spirula Studio 2026.10.16 及 Brush 30,000 步各用各自设置。SSIM/PSNR 来自留出视角；不是等计算预算的多场景独立评测。

## 工程实践

| 项目 | 边界 |
|---|---|
| 输入 | 已有 Blender 场景；不是单目照片/视频重建器；可以导入外部 splat |
| 环境 | 5.4 插件要求 Blender 5.3，Windows/Linux x64；NVIDIA 已测试，AMD/Intel 尚未验证，不支持 macOS |
| 训练 | Pro 本地 Strata，Standard 可导出数据给第三方；没有统一公开权重 |
| 许可 | 插件 GPL-3.0-or-later；独立 Strata 专有许可。付费发行，当前公开源码仓库未核实 |
| 源码运行时序图 | **不适用**：未获得可运行的 5.4 源码/训练器实现，不能将手册流程冒充实际代码调用图 |
| 复现 | 仅核对公开手册，没有安装/购买、没有在 RTX 3070 或其他设备运行 |

## 局限与风险

- 静态时间轴快照不是时变场景或动力学预测模型。
- 显示用体素碰撞墙地不等于抓取用接触代理；3DGS 高质量渲染也不保证毫米级测量误差。
- 在自己的 Real2Sim 场景中应分别验收留出视角、独立尺度、相机坐标、碰撞形状、惯性、摩擦、关节和任务级接触误差，不能仅凭视觉指标认定仿真可用。参见 [Real2Sim 路线](../../roadmap/depth-real2sim.md) 与 [3DGS 原始论文](./paper-rcl-2308-04079-3d-gaussian-splatting-for-real-time-radiance-fie.md)。
- 当前无可核对的完整实现/独立复现；历史文档提到源码伴随包，但未找到作者当前公开仓库，不能把同名 GitHub 工具当作本项目。

## 参考来源

- [官方一手材料通读记录](../../sources/sites/splatgen-guide-5-4.md)

## 关联页面

- [Blender](./blender.md)：场景、相机、材质与渲染器。
- [机器人仿真场景生成](../methods/robot-simulation-scene-generation.md)：外观与物理资产的分层交付。
- [视觉三维重建](../methods/visual-3d-reconstruction.md)：几何、相机与留出视角验收。

## 推荐继续阅读

- [3D Gaussian Splatting 原始论文](./paper-rcl-2308-04079-3d-gaussian-splatting-for-real-time-radiance-fie.md)：理解高斯渲染的基础。
- [Real2Sim 路线](../../roadmap/depth-real2sim.md)：拆分视觉外观、几何、接触与物性评估。
