---
type: entity
project_id: demofoundry-photorealistic-robot-data
arxiv: "2611.34671"
project: https://robbinw.github.io/DemoFoundry-Web/
code: https://github.com/RobbinW/DemoFoundry
tags: [paper, real2sim, simulation, synthetic-data, manipulation, cuhk-sz, dexforce, foshan-university]
status: complete
updated: 2026-11-29
summary: "用编码智能体构造仿真任务和代理重放，以配对训练的渲染器改写外观，保留仿真执行所得状态和动作，生成可用于视觉机器人策略训练的数据。"
original:
  - ../../sources/papers/demofoundry_arxiv_2611_34671.md
sources:
  - ../../sources/papers/demofoundry_arxiv_2611_34671.md
  - ../../sources/sites/demofoundry-project.md
  - ../../sources/repos/demofoundry.md
  - ../../sources/datasets/demofoundry-real-proxy.md
related:
  - ./paper-agentic-real2sim.md
  - ./paper-comsim.md
  - ../methods/sim2real-transfer-workflow.md
  - ../methods/diffusion-policy.md
  - ../tasks/manipulation.md
  - ../../roadmap/depth-embodied-data.md
---

# DemoFoundry：用编码智能体与生成渲染合成机器人数据 / Toward Scalable Photorealistic Robot Data with Coding Agents and Generative Rendering

## 一句话定义

先让物理仿真产生可执行动作和标签，再让参考图像条件的视频渲染器改变同一轨迹的外观。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| RGB | Red Green Blue | 相机参考画面及策略训练所用视觉观测 |
| LoRA | Low-Rank Adaptation | 在冻结视频骨干上做配对数据适配 |
| FVD | Fréchet Video Distance | 衡量视频分布差异，不是任务成功率 |
| DP | Diffusion Policy | 用同一生成数据作真机训练对照之一 |

## 核心信息

| 字段 | 内容 |
|---|---|
| 机构 | 香港中文大学（深圳）、跨维智能（DexForce Technology Co., Ltd.）、佛山大学（Foshan University） |
| 版本 | [arXiv:2611.34671v1](https://arxiv.org/html/2611.34671v1)，2026-11-25 |
| 释放范围 | Marvin 示例与 H3 推理源码、部分配对视频发布包、H3 适配器；未验证其他训练代码或权重公开 |

## 为什么重要

看起来像真机的视频不一定保留接触和动作标签。DemoFoundry 把行为生成与外观生成分离，让“该往哪动”由物理轨迹决定，也允许直接比较同一批轨迹使用不同视觉输入时的策略表现。

## 核心原理

1. 对已有机器人录像，智能体利用轨迹状态、标定和分割对齐仿真代理，同相机视角重放，检查表示和任务进展后形成真实—代理配对；再用代理序列和真实首帧为条件，以真实视频监督适配 LTX-2.5 或 MiniMax-H3。
2. 到新场景，由场景参考、机器人规格、标定和指令产生仿真代码。程序读取对象位姿，因此可在布局变化后重用；失败轨迹在生成渲染前筛除。
3. 以代理首帧和真实环境外观产生布局匹配的参考图，再按窗口渲染。后窗复用前窗的末帧，状态和动作始终来自动力学执行；多路视频共享时间标签，但渲染器独立生成每个视角。

```mermaid
flowchart LR
  A["实拍 episode、状态与标定"] --> B["智能体重建与物理重放"]
  B --> C["通过对齐检查的真实—代理配对"]
  C --> D["训练生成式渲染器"]
  E["新场景参考、标定、任务"] --> F["编写可执行仿真任务"]
  F --> G["通过检查的代理视频、动作和状态"]
  D --> H["渲染代理视频外观"]
  G --> H
  G --> I["图像和仿真动作配对"]
  H --> I
  I --> J["训练 DP 或 π0.5"]
```

## 源码运行时序图

固定版公开 [Marvin 示例](https://github.com/RobbinW/DemoFoundry/tree/6c40eeb957347fcf38b0733f95fae8136b2d3772/examples/marvin) 与论文框架不同，只展开发布脚本所走的已知工作站和左腕 H3 演示。

```mermaid
sequenceDiagram
  participant U as run.py 和 render_wrist.sh
  participant S as src.simulate
  participant E as src.export_episode
  participant H as inference.h3.render
  U->>S: 读取标定参考帧并执行双臂堆叠
  S->>S: 验证堆叠与关节轨迹
  S-->>U: 任务检查通过
  U->>E: 导出三路代理视频与 episode.npz
  E-->>U: 写视频帧到控制步映射
  U->>H: 用左腕参考和六秒代理，加载 H3 与适配器
  H-->>U: 输出左腕渲染视频
```

## 实验与评测

| 对照 | 作者报告 | 怎么读 |
|---|---|---|
| H3 配对适配前后 | FVD 808.74→258.81；EventAlign（±0.5 s）80.95%→95.23% | 表 2 用保留实拍对看视觉质量；表 3 将生成视频与代理对齐看动作一致性 |
| π0.5 真机，50 条/任务 | 纯仿真 27.8%，纯 DemoFoundry 60.0%，仅实拍 62.2% | Marvin M6S，三任务，每条件每任务 30 次；纯仿真与纯生成共享 50 条轨迹，区别是视觉观测 |
| 实拍 50 + 生成 100 / 任务 | π0.5 82.2%，DP 72.2% | 混合训练条件，不能误读为生成数据单独达到的结果 |
| 纯生成数量缩放 | π0.5 在 25→200 条/任务时 42.2%→85.6% | 同一三任务和优化预算；不说明任意任务或渲染器都服从相同趋势 |

## 与其他工作对比

[Agentic Real2Sim](./paper-agentic-real2sim.md) 以已观测的真实片段重建和对齐仿真；DemoFoundry 在配对重建之后训练可重用的外观生成器，并编程生成未收集目标示范的新场景任务。[ComSim](./paper-comsim.md) 也以配对数据、代理仿真和生成渲染弥合外观差异；本文表 1 强调的是使用智能体构建多源配对并生成新场景任务，不是声称最早使用生成渲染。

## 工程实践

Marvin 示例先生成 50 Hz 的关节状态和动作目标、三路 25 fps 代理视频，并带 `frame_state_index`；左右腕镜头的投影和状态采样不能仅按帧号硬配。仓库给出 H3 单左腕六秒的重放范例，需要 Blender、CUDA 和相应模型环境。实际核对 GitHub 预览视频轨道与文件清单，未运行全链路或真机。

## 局限与风险

- “不需目标示范”不等同于无数据：需要真实场景参考、标定、配对渲染训练数据、机器人说明和可行的仿真任务。
- 长时段存在自回归漂移，不同相机外观可能不一致；外观变化实验的三类变化在训练覆盖内。
- 论文记载 1,884 对；发布数据的 1,892 个视频文件为 946 个可配对目录，没有足够信息说明两者的映射。H3 适配器按模型许可使用，不沿用仓库根的 MIT 承诺。

## 结论

用仿真统一行为与动作，再用配对渲染弥合视觉差距，在三项真机操作上优于同轨迹只用代理图像的训练。

- 先验证仿真动作完成任务，再区分图像好看与接触、时序仍对齐。
- 比较真实和生成训练时保持演示数与任务口径，混合数据单列；生成预算需区分一次性编程与增量渲染。
- 决策时查清标定输入、公开数据覆盖以及模型权重许可，不能从示例脚本推断完整训练已发布。

## 关联页面

- [移动和桌面操作中的机器人操作任务](../tasks/manipulation.md) · [Sim2Real 工作流](../methods/sim2real-transfer-workflow.md)
- [Diffusion Policy](../methods/diffusion-policy.md) · [具身数据纵深路线](../../roadmap/depth-embodied-data.md)

## 参考来源

- [论文全文归档](../../sources/papers/demofoundry_arxiv_2611_34671.md)
- [项目与演示](../../sources/sites/demofoundry-project.md) · [源码与渲染器](../../sources/repos/demofoundry.md) · [配对数据](../../sources/datasets/demofoundry-real-proxy.md)

## 推荐继续阅读

- [作者的配对与新平台三视角对照](https://robbinw.github.io/DemoFoundry-Web/)
