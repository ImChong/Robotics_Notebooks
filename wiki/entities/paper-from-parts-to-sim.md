---
type: entity
project_id: from-parts-to-sim
title: From Parts to Sim
arxiv: "2612.39800"
project: https://yinoqifu00.github.io/parts-to-sim/
tags: [paper, articulated-assets, 3d-generation, simulation, sim2real, joint-dynamics, urdf, usd]
status: complete
updated: 2026-12-26
summary: "自下而上的component→rigid link→joint资产生成，自回归统一细粒度网格、运动树及可编辑物理行为先验。430K part-aware+30K sim-ready共训，Franka三任务真机27/60；实现和权重尚未公开。"
original: ../../sources/papers/from_parts_to_sim_arxiv_2612_39800.md
sources:
  - ../../sources/papers/from_parts_to_sim_arxiv_2612_39800.md
  - ../../sources/sites/from-parts-to-sim.md
related:
  - ./articraft.md
  - ./physx-omni.md
  - ./dataset-interndata-a1.md
  - ./paper-physforge-physics-grounded-3d-assets.md
  - ../methods/robot-simulation-scene-generation.md
  - ../methods/robot-model-description-workflow.md
---

# From Parts to Sim：从细粒度部件生成可动、带物理属性的仿真资产

## 一句话定义

给定图片或文本，模型先生成细粒度几何component，再组合为刚性link、连接关节树并预测物理行为描述，确定性派生SI质量惯性与关节drive属性，主格式USD/Isaac Sim，同时支持URDF交换。

## 英文缩写速查

| 缩写 | 全称 | 含义 |
|---|---|---|
| DFS | Depth-First Search | 深度优先排序 |
| VQ-VAE | Vector-Quantized Variational Autoencoder | 离散几何编码 |
| PBR | Physically Based Rendering | 物理材质渲染 |
| USD | Universal Scene Description | 场景与仿真资产格式 |
| URDF | Unified Robot Description Format | 运动学与惯性描述交换 |
| ARI | Adjusted Rand Index | 组件分组一致性 |
| NMAE | Normalized Mean Absolute Error | 相对专家物理先验的归一误差 |

## 为什么重要

例如抽屉面板、螺钉和把手可以是多个几何component，却作为一个刚体平移；小锁扣反而应独立关节。把mesh当link会引入多余关节；把每个link合成巨型mesh则损失细节。这个工作把几何分辨率与运动学复杂度解耦，并避免全部动力学写成相同sim默认值。

## 核心原理

```mermaid
flowchart LR
  A["图片或文本条件"] --> B["全局 Layout"]
  B --> C["局部组件几何离散码"]
  C --> D["CreateLink：多个组件共用刚体"]
  D --> E["CreateJoint：运动树、限位、行为"]
  E --> F["确定性物理 resolver"]
  F --> G["USD PhysX 与 URDF 转换"]
  G --> H["Isaac Sim 验证及轨迹采集"]
```

1. 以MegaParts局部网格tokenizer为基础，归一局部mesh、球面VQ codebook 65,536，基于prefix的因果SDF解码及marching cubes；Qwen3-VL-8B语言词表增加原子geometry tokens，不把离散码拆为普通文本。
2. 布局先行、按运动树DFS遍历link、每link内部按组件接触与bbox大小排序；辅助几何收缩只用于确定连通序，不改变真实几何。CreateLink封口、CreateJoint随后连接。任意component恰归一个link，K≤N。
3. 两种任务标记（part-aware/sim-ready）明确终止点，无标注的part数据只监督layout/geometry；sim数据监督完整四族。族内先平均再等权，避免超长几何码淹没关节记录。430K part-aware+30K sim-ready，100K上下文阶段起1:1采样；37k更新，最大256K上下文，不是机器人政策训练步数。
4. Mobility-PhyX增强几何和拓扑：语义匹配/支撑点配准外部部件，双向子树/父树替换时重算关节参数和碰撞条件。VLM为材质、质量、恢复性、施力和时间提供行为先验，结合物理公式转换。

## 工程实践

### 将行为先验转换到关节驱动

| 类型 | 刚度 K | 阻尼 D |
|---|---|---|
| 非恢复移动结构（抽屉） | 0 | F × T / Δx |
| 非恢复转动结构（门） | 0 | F × 力臂 × T / Δθ |
| 恢复移动结构（弹簧按钮） | Fhold / Δx | 2ζ√(Km) |
| 恢复转动 | Fhold × 力臂 / Δθ | 约 2ζ × 惯性力臂 × √(Km) |

F是期望的操作力，T为运动范围内平均遍历时间，非恢复零K不等于无摩擦；ζ为阻尼比，作者采1–1.2。质量m以child质量作有效移动质量近似；转动采用点质量惯量近似。**操作力不是驱动的最大力/力矩**，输出限独立。真实物体的摩擦、detent、软关闭、位置依赖阻力需独立标定。

训练质量估计：材质密度ρ与bbox体积乘统计有效体积系数δ。推理直接生成mass，再以碰撞几何计算COM与惯量，避免将非闭合mesh体积视为可靠真值。PBR一次TRELLIS.2推理后拆回各part UV；文字、符号独立生成投影残差并经几何/OCR对齐检查。

| 属性 | 来源 |
|---|---|
| mesh、link group、mass、关节类型/父子/轴/限位 | 自回归生成 |
| 恢复类型、操作/保持力、遍历时间或阻尼比 | 自回归生成行为描述 |
| COM、惯性、K/D | 确定性由几何及行为量推导 |
| USD | 主要验证/执行/轨迹采集格式，PhysX joint drive |
| URDF | 交换格式，标准URDF不足以完整表示刚度与驱动，转换脚本需恢复字段 |

验证应包含mesh引用、树根、无环、变换和参数有限、整行程、固定时长不发散或发生阻碍动作的碰撞。该论文没有公开代码：截至核验日官网Code按钮禁用，未见权重/Mobility-PhyX数据或导出脚本；文中系统流程不是可直接运行的代码。本地只能按论文公式推导，不能称官方实现测试。

## 评测与结果

| 指标 | 作者报告 | 条件 |
|---|---|---|
| 几何 | PSNR12.17、CD0.02、F-score.52 | 30视图深度渲染，非RGB照片PSNR |
| 关节 | 类型92%、轴3.4°、origin.21、limit.03 | 匹配links，轴符号不惩罚，origin/limit归一误差 |
| 结构 | component F1 .80、group ARI .75、joint F1 .84、edge F1 .90 | Held-out PartNet-Mobility |
| 加载 | 100% | 图像对比多个方法也100%，不是实例真值 |
| 质量/阻尼/刚度 | .07/.09/.05 | NMAE相对专家更正先验，不是实测 |
| 文本生成 | PSNR10.71、kinematic .80、CLIP-T22.8 | CLIP用8视图法向，Articraft kinematic同为.80 |

训练/检索/增强/校准明确排除测试实例与其注释。直接mesh与link合并导致类型准确率.94但深度PSNR仅3.21；每component一个link类型.22；完整模型.92/12.17。关节评价使用GPT-5.6 Sol对单独运动视频分5项独立0–4分（移动part、type、axis、range、stability）权重.20/.25/.25/.20/.10，按max(Nref,Npred)归一，未匹配计零，不评不可见D/K。专家更正平均4.82%，操作力范围更正20.8%；物理先验尚非真实系统辨识。

### 仿真数据训练与真实迁移

```mermaid
flowchart TD
  A["生成 USD 资产"] --> B["专家策略读取特权仿真状态"]
  B --> C["碰撞及任务成功后仿真回放"]
  C --> D["保留多视图 RGB、本体、动作和指令"]
  D --> E["联合微调 π0.5 三任务"]
  E --> F["未见仿真资产评测"]
  E --> G["同一 checkpoint 实体 Franka"]
```

| 三任务（各20次/域） | 仿真 | 真机 |
|---|---:|---:|
| 合笔记本 | 20/20（100%） | 12/20（60%） |
| 关微波炉 | 17/20（85%） | 8/20（40%） |
| 开微波炉 | 13/20（65%） | 7/20（35%） |
| 等权均值 | 50/60（83.3%） | 27/60（45.0%） |

Franka/Robotiq85；相同policy checkpoint，纯生成资产仿真成功轨迹微调、不用真实测试物体的数据、不做对象适配；原π0.5真机全失败。代表性任务的默认阻尼/刚度与生成值使**仿真专家轨迹采集**从0%到近100%，不是部署策略真机100%。未见论文给出总轨迹数量或具体控制频率，不补写。

## 对比与选型

| 方法 | 侧重点 |
|---|---|
| From Parts to Sim | 独立细组件、刚体链接和可编辑行为先验共同生成 |
| Articraft | 代码式/结构化关节资产；文本kinematic .80相同 |
| PhysX-Omni | 刚体、柔体和关节资产多种类型的物理属性 |
| JODA（论文讨论） | 已有资产的连续关节动力学场，干摩擦/保守力/阻尼精化 |

## 结论

其结构化关节行为描述为自动化仿真资产提供更可信起点，能提升仿真采样价值，尤其是铰链/抽屉。但物理先验与实际对象辨识必须保持边界，真实迁移成绩仍有明显sim2real差值。

## 局限与风险

- 语义模糊时旋钮/按钮可能外观一致但运动类型不同，极端未见形状或文本仍可能导致错误结构。
- 专家更正不是真实测量；计算CoM/inertia与D/K是简化模型，不能据此证明真实安全或精度。
- AR长上下文需要KV缓存，逐件1024³网格提取成本高；没有可信实时数字，部件个数不能直接推算速度。
- 未公开代码、模型、完整数据，不能直接复现；论文的USD验证口径不代表所有仿真器兼容，URDF不完整表达PhysX驱动。
- 真机仅三任务各20次，未复现，无法外推至所有操作对象或人形控制。

## 关联页面

- [Articraft](./articraft.md)
- [PhysX-Omni](./physx-omni.md)
- [InternData-A1](./dataset-interndata-a1.md)
- [PhysForge](./paper-physforge-physics-grounded-3d-assets.md)
- [仿真场景生成](../methods/robot-simulation-scene-generation.md)
- [机器人/物理资产描述工作流](../methods/robot-model-description-workflow.md)

## 参考来源

- [论文原文及A–P补充、公式与试验](../../sources/papers/from_parts_to_sim_arxiv_2612_39800.md)
- [项目官网与发布状态](../../sources/sites/from-parts-to-sim.md)

## 推荐继续阅读

- [仿真场景生成](../methods/robot-simulation-scene-generation.md)：生成的资产必须通过功能与动力学校验。
- [机器人模型描述工作流](../methods/robot-model-description-workflow.md)：正确区分link、visual/collision、inertia和joint属性。
