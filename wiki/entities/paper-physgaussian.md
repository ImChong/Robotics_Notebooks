---
type: entity
project_id: physgaussian
arxiv: "2311.12198"
venue: "CVPR 2024"
project: https://xpandora.github.io/PhysGaussian/
code: https://github.com/XPandora/PhysGaussian
tags: [paper, gaussian-splatting, physics, deformable]
status: complete
updated: 2026-12-16
original:
  - ../../sources/papers/physgaussian-cvpr-2024.md
sources:
  - ../../sources/papers/physgaussian-cvpr-2024.md
related:
  - ../methods/robot-simulation-scene-generation.md
  - ../methods/robot-simulation-integration.md
  - ./paper-megas-2606-23455.md
summary: "PhysGaussian 将静态 3D 高斯重建作为 MPM 仿真的粒子表示，再直接渲染变形后的高斯。"
---

# PhysGaussian：把物理变形写回三维高斯 | Physics-Integrated 3D Gaussians for Generative Dynamics

## 一句话定义

PhysGaussian 用同一套三维高斯表示连接场景重建、物质点仿真和渲染，不必另抽取三角或四面体网格来绑定可见表面。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
| --- | --- | --- |
| 3DGS | 3D Gaussian Splatting | 用带位置、协方差和外观的高斯表示场景 |
| MPM | Material Point Method | 将粒子状态与背景网格交替交换以推进连续体 |
| SH | Spherical Harmonics | 表示高斯的视角相关外观 |
| PSNR | Peak Signal-to-Noise Ratio | 衡量图像与参考图像的差异，不衡量材料识别 |

## 为什么重要

用单独的物理网格驱动渲染时，还要维护从网格到可见表面的绑定。PhysGaussian 减少了这层转换；代价是重建质量、粒子体积、材料和边界设置会直接影响模拟。

## 核心机制

先重建静态高斯，再将选中的高斯中心用于粒子初始化，必要时填补内部粒子以免把实体当成薄壳。MPM 按材料模型推进粒子位置与变形，更新渲染用的高斯协方差和局部旋转。非牛顿黏塑性、颗粒、塑性金属与弹性体是文中演示的类别，不表示仅凭图片自动识别物性。

```mermaid
flowchart LR
    A["静态多视图重建"] --> B["高斯与仿真配置"]
    B --> C["初始化粒子，按需填充内部"]
    C --> D["MPM 推进位置和变形"]
    D --> E["更新可渲染高斯"]
    E --> F["新视角动态帧"]
```

## 工程实践

判断能否用于机器人仿真，先用已知载荷和材料参数核对形变或接触结果，再看渲染。几何配准、单位和材料标定仍需另做。下图为固定版本 `gs_simulation.py` 的可选渲染路径，未实际运行。

```mermaid
sequenceDiagram
    participant C as gs_simulation.py
    participant G as 高斯检查点
    participant M as Warp MPM
    participant R as 高斯光栅器
    C->>G: load_checkpoint 读取 PLY
    C->>M: load_initial_data_from_torch
    loop 每帧的物理子步
        C->>M: p2g2p
    end
    M-->>C: 导出粒子位置、协方差和旋转
    C->>R: 可选光栅化，输出帧
```

## 实验与评测

论文用合成的格点形变场景报告 PSNR，并展示不同物性场景。作者给出的简单形变例子达到 25–36 FPS；这是文中特定场景，不能推到所有粒子数和材料，也不能将图像分数当作实测接触或应力验证。

## 与其他工作对比

普通静态 3DGS 不包含材料演化。PhysGaussian 将连续体变形用于新增运动；[MeGAS](./paper-megas-2606-23455.md)进一步研究热物性场景编辑及表面表现，不能从视觉对照反推力学求解精度。

## 局限

原文的材料参数需手工设置，且未处理随运动变化的阴影。用户提供的是作者仓的 fork，不另建节点，也不能由此认定视频采用了该程序。公开可读不意味着统一授权：作者代码快照根目录未见许可证，渲染子模块和依赖按各自条款核对。

## 结论

「所见即所仿」指仿真与渲染共享高斯表示，不是从外观直接测得真实物性。

## 关联页面

- [机器人仿真场景生成](../methods/robot-simulation-scene-generation.md)：区分重建资产、物理属性标定与仿真验证。
- [机器人仿真集成](../methods/robot-simulation-integration.md)：渲染、物理求解与机器人接口分层。

## 参考来源

- [CVPR 正式论文](https://openaccess.thecvf.com/content/CVPR2024/html/Xie_PhysGaussian_Physics-Integrated_3D_Gaussians_for_Generative_Dynamics_CVPR_2024_paper.html) · [作者仓库](https://github.com/XPandora/PhysGaussian) · [用户提供的 fork](https://github.com/EGuney-1/PhysGaussian) · [来源归档](../../sources/papers/physgaussian-cvpr-2024.md)

## 推荐继续阅读

先读论文的变形与内部填充，再对照作者代码的物性配置与每帧子步。
