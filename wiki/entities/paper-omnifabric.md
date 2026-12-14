---
type: entity
project_id: omnifabric
arxiv: "2609.30234"
project: https://humansensinglab.github.io/OmniFabric/
code: https://github.com/humansensinglab/OmniFabric
tags: [paper, 3d, garment, texture, simulation]
status: complete
updated: 2026-12-14
related:
  - ../methods/visual-3d-reconstruction.md
  - ../methods/engineering-simulation-workflow.md
original:
  - ../../sources/papers/omnifabric_arxiv_2609_30234.md
sources:
  - ../../sources/papers/omnifabric_arxiv_2609_30234.md
  - ../../sources/repos/omnifabric.md
summary: "从单张服装参考图估计可缝合裁片，生成多视角粗纹理，再在二维裁片坐标中去除烘焙阴影和投影畸变。"
---

# OmniFabric：在裁片坐标中生成一致的三维服装纹理 | Coherent UV Space Texture Synthesis for 3D Garment Reconstruction

## 一句话定义

OmniFabric 从一张照片估计服装裁片和缝合结构，先合成视图再把纹理投到裁片，最后去掉烘焙进纹理的褶皱、阴影和投影失真。

## 英文缩写速查

| 缩写 | 英文全称或含义 | 说明 |
| --- | --- | --- |
| UV | U–V Texture Coordinates | 在展开的二维裁片上给纹理定位 |
| LPIPS | Learned Perceptual Image Patch Similarity | 衡量纹理与参考的感知距离，越低越好 |
| PBR | Physically Based Rendering | 基于物理的渲染；本文不预测完整材质参数 |

## 为什么重要

如果把照片中的阴影直接印在贴图上，换光照时旧阴影仍在。二维裁片上的归一化颜色纹理可随重新缝合、布料形变和新灯光使用，且不等于恢复照片中的真实布料材料。

## 核心机制

单张参考图不要求另输入实体扫描或手工裁片；流程依赖 ChatGarment 等上游预训练模型估计裁片与缝合，再用布料仿真得到中性几何。生成器对齐正面，补齐不可见视角并投影到 UV 图集。扩散 Transformer 结合正面参考和裁片上的三维位置图，将粗贴图归一化。看不到的一面是生成补全，不是直接测量。

```mermaid
flowchart LR
    photo["单张服装参考图"] --> pattern["预测裁片和缝合并仿真"]
    photo --> front["外观对齐正面"]
    pattern --> front
    front --> view["生成未见视角并投影到裁片"]
    pattern --> pos["构建三维位置图"]
    view --> refine["UV 域归一化纹理"]
    pos --> refine
    refine --> asset["重新缝合、换姿态与重打光"]
```

## 实验与评测

- 表 1 的合成纹理测试，OmniFabric 的 LPIPS 为 0.092、SSIM 为 0.868，表中最强对照 Hunyuan3D-2.0 为 0.223 和 0.712；衡量的是纹理，不能据此推断几何或布料物性更准确。
- 表 2 对 10 张真实输入招募 13 位受试者；平均总体名次 1.09，最强对照 2.10。背面合理性为人工判断，不是拿真实背面量测核验。
- CLO 示例使用归一化 RGB 作为基础颜色，粗糙度、金属度、反射和法线采用默认材质参数。示例说明资产可进行布料仿真和重打光，不说明从照片恢复了真实面料的力学或完整光学参数。

## 与对照方法比较

相比直接生成或投影贴图，OmniFabric 增加了以三维位置为条件的裁片空间净化。表 3 的替代模型组合仍可实现此过程，但 LPIPS 从默认方案的 0.092 变为 0.114；不把公开推理脚本当成论文默认服务路径。

## 源码运行时序图

按[固定提交](../../sources/repos/omnifabric.md)静态核对。公开脚本默认由 MiniMax-H3-360 经 ComfyUI 生成环绕视图，论文默认是 Veo 3。

```mermaid
sequenceDiagram
    autonumber
    participant E as run_pipeline.sh
    participant C as ChatGarment 与裁片仿真
    participant P as 多视角与投影模块
    participant N as OmniFabric 纹理归一化
    E->>C: 预测并仿真裁片，准备 UV 和位置图
    E->>P: 正面迁移，合成其他视角并投影
    P-->>E: 粗 UV 贴图
    E->>N: 粗纹理加正面参考和位置图
    N-->>E: 净化纹理与边缘扩张结果
    E->>C: 对新贴图执行最终服装仿真
```

## 工程实践与局限

上游估计错了裁片，纹理步骤不会自动修正几何；强镜面材料和看不见的背面仍可能不准。官方报告在 RTX A6000 48 GB 测试过公开推理，不能外推到小显存。复现前还需分别核查第三方模型许可和下载权限，未在本库实跑。

## 结论

单图可以生成一件便于重打光和重新仿真的服装资产；这不是对不可见细节和材料参数的精确反演。

## 关联页面

- [视觉三维重建](../methods/visual-3d-reconstruction.md)
- [工程仿真工作流](../methods/engineering-simulation-workflow.md)

## 参考来源

- [论文与补充材料归档](../../sources/papers/omnifabric_arxiv_2609_30234.md)
- [固定源码与依赖范围](../../sources/repos/omnifabric.md)

## 推荐继续阅读

- [项目页和交互示例](https://humansensinglab.github.io/OmniFabric/)
