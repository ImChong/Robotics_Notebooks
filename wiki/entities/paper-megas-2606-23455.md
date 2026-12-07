---
type: entity
project_id: megas-thermophysical-scene-editing
arxiv: "2606.23455"
venue: ECCV 2026
project: https://zju3dv.github.io/MeGAS/
code: https://github.com/zju3dv/MeGAS
tags:
  - paper
  - zju
  - ubc
  - 3dgs
  - 3d-reconstruction
  - scene-editing
  - physics-simulation
  - eccv-2026
status: complete
updated: 2026-12-07
original:
  - ../../sources/papers/megas-arxiv-2606-23455.md
related:
  - ../methods/visual-3d-reconstruction.md
  - ../methods/robot-simulation-scene-generation.md
sources:
  - ../../sources/papers/megas-arxiv-2606-23455.md
  - ../../sources/repos/zju3dv-megas.md
  - ../../sources/sites/megas.md
summary: "MeGAS 将温度场、相变本构和 MPM 形变接进 3D 高斯泼溅，用自适应增密修补大形变下的渲染裂缝；作者已开放模拟示例与本地回放器，未把视觉偏好评分当成材料预测验证。"
---

# MeGAS：面向热物理场景编辑的热力耦合动态高斯泼溅 / MeGAS: Thermomechanical Dynamic Gaussian Splatting for Thermophysical Scene Editing

## 一句话定义

**MeGAS 把已重建的 3D 高斯变成能随温度演化和材料相变而变形、同时可渲染的场景表示。** 输入不是热成像或温度反演，而是带位姿的 RGB 图像、预设材料和可编辑的热源边界。

## 英文缩写速查

| 缩写 | 英文 | 在本文中的作用 |
|---|---|---|
| 3DGS | 3D Gaussian Splatting | 用有位置、协方差和外观的高斯表示并渲染场景 |
| MPM | Material Point Method | 在粒子和计算网格之间传递状态，计算形变和接触 |
| LBM | Lattice Boltzmann Method | 更新网格中的热对流、热扩散及相关流动 |
| StVK | Saint Venant–Kirchhoff | 论文示例中的固态弹性本构 |
| PBR | Physically Based Rendering | 相变导致的反射等材质变化尚未纳入 |

## 核心信息

| 项 | 内容 |
|---|---|
| 论文 | [arXiv 2606.23455v1 HTML](https://arxiv.org/html/2606.23455v1) · [PDF](https://arxiv.org/pdf/2606.23455v1) · [会议海报](https://eccv.ecva.net/virtual/2026/poster/3980) |
| 团队 | 浙江大学 CAD&CG 全国重点实验室、英属哥伦比亚大学 |
| 作者 | Zesong Yang、Yuanhang Lei、Liyuan Cui、Yihang Chen、Jiaer Huang、Boming Zhao、Peter Yichen Chen、Hujun Bao、Zhaopeng Cui；前两位共同贡献，后者通讯 |
| 发布 | ECCV 2026；arXiv 2026-06-22；作者 2026-10-08 公布模拟代码和交互回放器，10-30 另公布接入 PhysStudio |
| 官方入口 | [项目与演示](https://zju3dv.github.io/MeGAS/) · [带补充材料 PDF](https://zju3dv.github.io/MeGAS/sources/pdf/ECCV26-MeGAS.pdf) · [代码快照](https://github.com/zju3dv/MeGAS/tree/9ef47db5433ff2482c6bc4f21b243d8934002506) |

## 为什么重要

普通 3DGS 重建出来的场景可以换视角，但自己不会融化；直接驱动高斯粒子变形又容易把薄长高斯拉成针状伪影，撕裂表面后也可能暴露不可靠的内部外观。MeGAS 分开处理两件事：**用显式热力耦合决定物体怎么变，再用拓扑自适应高斯维持变形后怎么看**。这将[三维视觉重建](../methods/visual-3d-reconstruction.md)与[可交互仿真场景生成](../methods/robot-simulation-scene-generation.md)联系起来，但不等于得到了机器人训练环境或工业热仿真工具。

## 核心原理

1. **重建与准备。** 根据带位姿 RGB 图像拟合 3DGS；惩罚过度各向异性，剔除缺乏外部观测支持的内部渲染高斯，再通过射线判定为 MPM 填入有体积的粒子。用于力学支撑的填充与可见高斯的外观并非一回事。
2. **热力双向状态传递。** 给高斯附加温度属性；MPM 将质量、动量及热状态送入网格，用户热源在网格施加边界，LBM 推进热对流扩散，网格温度与运动回到粒子。跨过材料温度阈值后切换本构（论文固态示例 StVK，熔融示例 Herschel–Bulkley 黏塑性），材料响应随之改变；冷却示例展示再凝固。
3. **回写与渲染。** 以弹性形变梯度将原始高斯协方差变换到新时刻，更新位置、方向和尺度。大形变造成表面稀疏或裂口时，由局部隐式面引导自适应增密。增密修复的是可见表面，不是裂纹力学的实验验证。

```mermaid
flowchart TD
  I["带位姿 RGB / 预先重建的高斯"] --> P["约束各向异性 · 过滤浮点 · 射线体积填充"]
  P --> M["粒子向网格投影质量、动量和温度"]
  B["热源 / 材料及边界设定"] --> L["LBM 网格热对流与扩散"]
  M --> L
  L --> S["回传粒子 · 按温度切换本构"]
  S --> M
  S --> D["形变更新高斯位置和协方差"]
  D --> R["局部隐式面引导补密 · RGB / 热场渲染"]
```

## 工程实践

[糖果屋示例](https://github.com/zju3dv/MeGAS/blob/9ef47db5433ff2482c6bc4f21b243d8934002506/scripts/1_run_candy_house.sh)用预先对齐的 `align_gaussian.ply`、jelly/foam 预设和球形热源。[模拟入口](https://github.com/zju3dv/MeGAS/blob/9ef47db5433ff2482c6bc4f21b243d8934002506/gs_simulation.py)加载模型、添加体积填充并实例化 `MPM_Simulator`；每隔 10 步保存渲染和变形张量。[回放入口](https://github.com/zju3dv/MeGAS/blob/9ef47db5433ff2482c6bc4f21b243d8934002506/gs_simulation_gui.py)用 `--mpm_path` 指向此次模拟输出目录。GUI 可旋转视角、播放和显示模拟热图，不是浏览器端服务，也不能用作热成像反演。作者 README 环境：PyTorch 2.0、CUDA 12.4、NVIDIA Warp 1.7.2，RTX 4070 Ti（12 GB）；本站未安装运行或复测。

## 源码运行时序图

```mermaid
sequenceDiagram
  actor U as 用户
  participant S as 1_run_candy_house.sh
  participant P as gs_simulation.py
  participant M as MPM_Simulator
  participant V as GaussianSplattingGUI
  U->>S: 启动糖果屋示例
  S->>P: 指定场景、固液材料和球形热源
  P->>P: 读取预对齐 PLY，计算内部填充
  P->>M: 初始化粒子、材料和热边界
  loop 模拟并定期保存
    P->>M: 推进模拟
    M-->>P: 变形高斯与渲染缓冲
    P->>P: 保存 PNG 和 deform NNNN 张量
  end
  U->>V: 传入 mpm_path
  V->>V: render 并回放、切换 RGB 与热图
```

## 实验与评测

- **主观排名，非物理计量。** 论文表 1 将每组四方法名次转成 4–1 分后跨视频、评审取平均。MeGAS 的物理观感、照片真实感、多视角一致性均分分别为 **3.731 / 3.654 / 3.577**；AutoVFX 为 **2.692 / 2.154 / 2.385**。比较使用相近编辑指令；DGE、AutoVFX 与 Gen-4.5 并非三个都有显式相变仿真。
- **隔离渲染差异。** §5.2 在 Original 3DGS、PhysGaussian、VR-DoH 和 MeGAS 上共用相同 MPM–LBM 模拟、热源、热扩散率与相变配置，图 8 对比内部浮点、针状伪影、表面裂口，不能用来单独证明热传导求解精度更高。
- **消融与压力示例。** 图 11 的全体起始即熔化会过早整体塌落，逐粒子按温度相变则从局部逐渐融化。图 13–14 展示加热后冷却凝固、多物体热交换与碰撞；为论文演示，非机器人或真实材料标定。

- **补充材料：** §F 所述用户研究有 27 人，每人评看 24 段视频；表 1 不能解释为真实物性准确率。§G 在相同热源与边界下用 Houdini 生成独立仿真参考，MeGAS/PhysGaussian 的表面 Chamfer 为 0.037/0.089、轮廓 IoU 为 0.789/0.435。§D 的糖果屋 MPM+LBM 约 6 ms 是单子步，IMLS 更新约 375 ms 是另一模块单次调用，不能将 6 ms 当端到端帧时间。

## 局限

温度是模拟状态，未从 RGB 恢复真实温度或热参数。论文未建模相变导致的材质外观变化（如 PBR 反射）；交互动画与偏好排名不等于温度、载荷、断裂等工程量通过实测。官方已公开可读的演示模拟和回放入口；不能由此断言论文所有重建训练、素材与实验都能自动复现。作者补充材料补报了对 Houdini 参考表面的对照，但该参考仍是仿真，不是实物测量。

## 结论

MeGAS 的可复用思路是用**热状态驱动本构切换，再为大形变单独维护渲染表面**。适合学习带物理先验的动态 Gaussian 编辑及构建演示；若要用于机器人接触训练或真实材料预测，应另做参数辨识、误差与边界条件验证。

## 关联页面

- [三维视觉重建](../methods/visual-3d-reconstruction.md) — 作为带位姿 RGB 与 3DGS 的输入阶段。
- [机器人仿真场景生成](../methods/robot-simulation-scene-generation.md) — 区分用于渲染的视觉资产与有接触/热状态的可仿真资产。
- [具身感知六种空间表征](../concepts/embodied-perception-six-spatial-representations.md) — 对照高斯外观表征与可参与物理计算的几何表征。

## 参考来源

- [3D Gaussian Splatting 原论文](https://arxiv.org/abs/2308.04079) — 外观与投影基线。
- [项目与演示核对](../../sources/sites/megas.md)

- [论文全文原始资料](../../sources/papers/megas-arxiv-2606-23455.md)
- [官方源码与示例核验](../../sources/repos/zju3dv-megas.md)

## 推荐继续阅读

先读[作者论文及补充材料](https://zju3dv.github.io/MeGAS/sources/pdf/ECCV26-MeGAS.pdf)附录 B、D、G，再看[固定版仿真和回放源码](../../sources/repos/zju3dv-megas.md)，分别核对热传输、渲染更新时间和参考几何。
