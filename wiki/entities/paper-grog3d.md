---
type: entity
project_id: grog3d
arxiv: "2612.16782"
venue: "arXiv preprint, 2026"
project: https://chinmay0301.github.io/grog3d/
code: https://github.com/facebookresearch/grog3d
tags: [paper, 3d-reconstruction, scene-generation, meta, ucsd]
status: complete
updated: 2026-12-14
related:
  - ../methods/visual-3d-reconstruction.md
  - ../methods/robot-simulation-scene-generation.md
  - ./paper-world-tracing.md
sources:
  - ../../sources/papers/grog3d-arxiv-2612-16782.md
  - ../../sources/repos/grog3d.md
original:
  - ../../sources/papers/grog3d-arxiv-2612-16782.md
summary: "Grog3D 用无位姿图像估计点云和相机，以点云约束体素生成器补全稀疏视角场景，导出网格及可选纹理；推理代码和权重为非商业研究许可。"
---

# Grog3D: 3D Grounded Generation of Complete Scenes from Sparse Views · 基于三维几何约束的稀疏视图场景补全

## 一句话定义

Grog3D 输入一张或多张没有外部相机位姿的照片，先估计相机和可见几何，再用生成模型补全被遮挡的部分，输出场景网格和可选纹理。补出的区域是推断，不是实测。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| VGGT | Visual Geometry Grounded Transformer | 上游重建器 VGGT-Ω 从图像估计点和相机 |
| DiT | Diffusion Transformer | 生成占据、几何和材质的主干 |
| ICP | Iterative Closest Point | 评测与训练目标处理用到的几何配准方法 |
| PBR | Physically Based Rendering | 纹理描述外观，不提供仿真碰撞、摩擦或质量 |

## 为什么重要

纯重建容易在遮挡区域留洞，纯生成又容易改掉已经拍到的几何。Grog3D 把估计的三维点作为生成约束，目的是既保留可见结构，又能补齐局部不可见面。它不是凭几张照片测出完整房间，更不提供未拍摄相邻房间的可靠结构。

## 核心原理

1. 冻结的 VGGT-Ω 从图像预测深度、相机和置信度，在首张参考图的坐标系下融合点云。未提供外部尺度时，不把它当作米制测量。
2. 点到体素编码器仅聚合局部点，再与多视图图像特征及相机信息一起约束生成。基于 TRELLIS.2 的生成器先采样稀疏占据，再生成并解码表面几何，纹理为可选步骤。
3. 生成器以合成室内外场景微调，训练目标按输入视锥范围裁切并对齐到重建坐标。真实评测不等同于全体冻结组件都只用合成数据训练。

```mermaid
flowchart LR
    I["一张或多张无位姿图像"] --> V["估计点云、相机与置信度"]
    V --> E["局部点到体素编码"]
    I --> F["多视图图像特征"]
    E --> G["条件流匹配：占据与几何"]
    F --> G
    G --> M["网格解码及修补"]
    M --> T["可选纹理生成与烘焙"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant U as CLI 或官方示例
    participant P as prepare_scene
    participant R as reconstruct_single
    participant W as write
    participant T as texture_single 和 bake
    U->>P: 传入有序图像和模型
    P-->>U: 返回点云、相机和图像特征
    U->>R: 以场景和种子生成体素与几何
    R-->>U: 返回解码网格
    U->>W: 导出原始及修补后的 PLY
    opt 启用纹理
        U->>T: 使用修补后的网格与视图特征
        T-->>U: 导出带纹理 GLB
    end
```

按[固定源码](https://github.com/facebookresearch/grog3d/tree/0522624e62ed656937bc6124c1ad338ef4ed14f0)中的 `run.py`、`example.py` 以及 `grog3d/inference/` 静态核对。分块路径另行融合重叠网格区域，图仅覆盖单块。

## 工程实践

| 项目 | 核查结果 |
| --- | --- |
| 机构 | Meta Reality Labs、加州大学圣迭戈分校（UC San Diego） |
| 发布范围 | [推理源码](https://github.com/facebookresearch/grog3d)、[权重](https://huggingface.co/facebook/grog3d)、[在线演示](https://huggingface.co/spaces/facebook/grog3d)；未核实完整训练管线和训练数据公开 |
| 许可 | 主体代码和自身权重为 FAIR 非商业研究许可，第三方依赖分别核对 |
| 显存 | 官方 README 建议本地推理使用至少 48 GB 显存；论文附录的 20/22 GB 分别是两个几何阶段的峰值，不是整个流程的最低配置 |
| 仿真接入 | 先核对尺度、孔洞和生成区域，再分件并配置碰撞及物理属性；网格和 PBR 纹理不是仿真就绪证明 |
| 本次核查 | 仅查论文、仓库和模型卡，未下载权重或运行推理 |

## 论文结果与局限

- 论文表 1 中，16 视图的 SCRREAM、ScanNet++ 和 Tanks & Temples F1 分别为 **0.896、0.880、0.862**，均为所列多视图对照中的最高值。F1 基于论文指定范围及配准协议，不是未对齐米制误差。
- 单图可用不等于单图最优：SCRREAM 单视图 F1 为 0.697，低于 VolFill 的 0.725。SCRREAM 多视图的召回也不是所有比较项最高。
- 补全受视角覆盖与上游点质量制约，户外仍可能有洞；输出是一个场景网格，不会自动拆成可独立编辑的物体和关节。

## 对比

相较于只输出可见点的 VGGT-Ω，Grog3D 可以生成局部遮挡面，但引入生成误差。相比单视图补全方向的 World Tracing，Grog3D 把多个视图的估计点与相机信息输入同一个几何生成流程；评测仍需按数据集与视图数比较。

## 结论

Grog3D 适合快速获得稀疏照片对应的场景网格草案，不应作为遮挡区域的测量工具。

- 固定参考图、视图数量和评测对齐协议，再比较重建结果。
- 将可见区域一致性与不可见区域合理性分开验收。
- 在机器人仿真中另做分件、碰撞、尺度与物性验证。

## 关联页面

- [视觉三维重建](../methods/visual-3d-reconstruction.md)
- [机器人仿真场景生成](../methods/robot-simulation-scene-generation.md)
- [World Tracing](./paper-world-tracing.md)

## 推荐继续阅读

- [论文正文和附录](https://arxiv.org/html/2612.16782v1)
- [作者项目页与可视化](https://chinmay0301.github.io/grog3d/)

## 参考来源

- [论文核对归档](../../sources/papers/grog3d-arxiv-2612-16782.md)
- [官方源码与模型归档](../../sources/repos/grog3d.md)
