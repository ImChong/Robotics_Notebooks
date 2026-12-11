---
type: entity
project_id: manifold-worldscape-3
arxiv: "2612.15307"
project: https://manifoldai-research.github.io/worldscape-V3-preview/
tags: [paper, embodied-ai, manifold]
status: complete
updated: 2026-12-11
original:
  - ../../sources/papers/worldscape_3_arxiv_2612_15307.md
sources:
  - ../../sources/papers/worldscape_3_arxiv_2612_15307.md
  - ../../sources/sites/worldscape_3.md
  - ../../sources/repos/worldscape_3_preview.md
related:
  - ../methods/robot-simulation-scene-generation.md
  - ../methods/generative-world-models.md
summary: "WorldScape 3.0 用可执行、可版本化的白盒场景连接多模态建场、物理模拟与因果神经渲染；公开网页预览不含论文后端。"
---

# WorldScape 3.0：面向开放交互的实景约束智能体世界模型 / WorldScape 3.0: Reality-Grounded Agentic World Models for Open-Ended Interaction

**团队：** 清华大学、Manifold AI、中关村学院、哈尔滨工业大学、浙江大学。**原文：** [arXiv:2612.15307v1](https://arxiv.org/abs/2612.15307v1)。

## 一句话定义

把可编辑、可运行的三维场景作为各客户端共享的事实来源，再由神经渲染器生成不同视角的画面；世界不是直接靠续写像素来维护。

## 英文缩写速查

| 缩写 | 英文 | 用途 |
|---|---|---|
| Scene IR | Scene Intermediate Representation | 保存场景几何、关节、状态与版本 |
| KV | Key–Value cache | 在单视角的因果生成中保留有限上下文 |
| glTF | GL Transmission Format | 网页预览载入的三维资源格式 |

## 为什么重要

更换材质外观不应改变抽屉关节、碰撞或物体状态。分开维护物理状态和视觉呈现，便于在同一场景测试编辑、扩展和多视角一致性。与 [WorldScape Policy 2.0](./paper-worldscape-policy-2.md) 不同，本论文研究场景构建与可交互呈现，不是根据观测输出机器人动作的策略。

## 核心原理与方法

建场智能体结合 Depth Anything 3 等几何观测和多模态规划，编译可版本化的白盒场景；确定性检查覆盖场景有效性并反馈修订。权威仿真推进状态，编辑可异步提交；深度/法线和视觉条件驱动 5B 因果神经渲染。客户端各有视角缓存，高层语义记忆按层次存放，不能用生成视频替代物理状态。

```mermaid
flowchart LR
    A["照片、视频或文本"] --> B["几何感知与建场智能体"]
    B --> C["版本化白盒 Scene IR"]
    C --> D["编译、校验与修订"]
    D --> E["权威物理状态"]
    E --> F["每视角深度与法线"]
    F --> G["5B 因果渲染及视角缓存"]
    H["用户编辑或交互"] --> C
    G --> I["客户端画面"]
```

## 评测

§3.2.2 使用同一建场模型对三个 81 帧片段比较资产复用：平均由 58.8 降到 38.5 分钟/片段，合计工具调用 801 降到 629；只是小案例，不是大规模质量或吞吐基准。文中超过 30 FPS 指神经画面生成，不能当作从输入到交互的延迟，也不是机器人闭环频率。单图重建清华校门、搬包裹、开门是虚拟场景演示；四种渲染风格复用同一相机/几何条件。

## 工程实践

按场景版本记录编辑，分开测量校验耗时、物理步时、画面吞吐及跨视角状态一致性。以下是固定提交中**公开白盒浏览器预览**的源码时序，不是论文物理服务或神经推理流程。

### 源码运行时序图

```mermaid
sequenceDiagram
    participant UI as index.html
    participant View as whitebox-viewer.js
    participant Assets as 场景清单及 glTF
    participant Render as Three.js 渲染器
    UI->>View: 初始化查看器与场景菜单
    View->>Assets: 获取 worlds.json 和选中场景资源
    Assets-->>View: 场景及相机路径数据
    View->>View: 对齐场景并构造相机巡游曲线
    loop 浏览器动画帧
        View->>View: 更新巡游或交互相机位姿
        View->>Render: render(scene, camera)
    end
```

## 局限与风险

物理覆盖以刚体、高度场与关节为主，不代表布料、颗粒和流体仿真；语义反馈不保证修正细粒度拓扑。尚未核实论文后端、训练数据或渲染权重开放。此处仅审读公开网页源文件，未复现 GPU 渲染指标或运行真机。

## 结论

可复用思路是让物理与交互共享一个可校验的场景表示，再把高保真渲染放在独立层。当前公开预览适合查看白盒资产与巡游，不能用来复现实验全栈。

## 与其他工作的对比

| 对比维度 | WorldScape 3.0（本文，arXiv:2612.15307） | 纯视频生成式世界模型 | 传统手工仿真场景管线 |
|---|---|---|---|
| **核心场景表示** | **可版本化白盒度量场景** + 权威物理状态（刚体/高度场/关节）+ 条件神经渲染分离 | 像素/隐空间端到端生成未来帧，缺乏共享权威几何与版本化编辑 | 人工建模资产 + 传统图形光栅/路径追踪 |
| **资产复用与交互证据** | §3.2.2 三个 81 帧片段比较复用效果：平均建场 **58.8→38.5 分钟**，工具调用 **801→629**；神经画面生成 >30 FPS | 难以保证多视角长期几何与物理状态一致性 | 物理一致但跨风格/多模态快速建场自动化成本高 |
| **适用与开放边界** | 公开白盒浏览器预览可看资产与巡游；物理尚未涵盖布料/颗粒/流体，后端与权重未确认开放 | — | 见 [机器人仿真场景生成](../methods/robot-simulation-scene-generation.md) |

## 关联页面

- [机器人仿真场景生成](../methods/robot-simulation-scene-generation.md)
- [生成式世界模型](../methods/generative-world-models.md)

## 参考来源

- [论文全文核对与版本归档](../../sources/papers/worldscape_3_arxiv_2612_15307.md)
- [官方项目页与公开范围核对](../../sources/sites/worldscape_3.md)
- [浏览器预览源码固定提交](../../sources/repos/worldscape_3_preview.md)

## 推荐继续阅读

- [机器人仿真场景生成](../methods/robot-simulation-scene-generation.md)
- [生成式世界模型](../methods/generative-world-models.md)
