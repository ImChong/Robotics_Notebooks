---
type: method
tags: [robotics, simulation, data]
status: complete
updated: 2027-01-02
summary: "将布局、资产、语义和任务约束编译为可重置、可执行、可复核的仿真场景。"
sources:
  - ../../sources/papers/robocasa_scene_generation_reading_arxiv_2406_02523.md
original:
  - ../../sources/papers/robocasa_scene_generation_reading_arxiv_2406_02523.md
related:
  - ../entities/paper-hy-world-3.md
  - ../entities/paper-sceneanything.md
  - ../entities/project-nobody-webgpu.md
  - ../entities/mora-world.md
  - ../entities/paper-from-parts-to-sim.md
  - ../entities/paper-spatial-coding-first-exam.md
  - ../entities/paper-3d-coding-survey.md
  - ../concepts/robot-simulation-three-layers.md
  - generative-data-augmentation.md
  - ../entities/paper-notebook-robocasa-large-scale-simulation-of-everyday-task.md
  - sim2real-transfer-workflow.md
---

# Robot Simulation Scene Generation · 机器人仿真场景生成

## 一句话定义

将布局、资产、语义和任务约束编译为可重置、可执行、可复核的仿真场景。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| MJCF | MuJoCo XML Configuration Format | MuJoCo 模型和场景描述 |
| LLM | Large Language Model | 可帮助提出复合任务候选 |
| BC | Behavior Cloning | 使用仿真示范做行为克隆 |

## 为什么重要

视觉效果只是其中一层。厨房看起来真实，门仍可能缺碰撞体、把手机构或可达的操作位；这样的场景不能成为可靠训练样本。

## 主要技术路线（核心机制）

分别管理空间布局、外观风格、可交互设备和对象语义。RoboCasa v1 区分布局与风格，用资产库装配厨房；论文的 120 个初版场景与 100 项任务不是后续 RoboCasa365 的发布数字。其复合任务由语言模型辅助提出，再由人筛选并实现成功条件；示范扩展是再下一层。

```mermaid
flowchart LR
    A["布局、样式和种子"] --> B["实例化家具和对象"]
    B --> C["挂接碰撞、关节、语义标签"]
    C --> D["添加任务、初始状态及成功判据"]
    D --> E["稳定性、可达性和重置检查"]
    E --> F["轨迹采集／评测快照"]
```

- [Panova 1.0](../entities/paper-panova.md)：根据提示生成单中心 360° ERP 外观，适合环境贴图或后续重建候选；进入可交互仿真前必须另做度量几何、相机平移视差、碰撞与可通行性验收。
- [Alchemy3D](../entities/paper-alchemy3d.md)：源资产图文条件编辑生成几何和外观变体；不是关节化、质量、惯量或摩擦物理验证。

## 工程实践

1. 给每种资产留下尺度、质量/惯量、碰撞代理、关节限位、语义与许可记录；视觉网格和碰撞网格不必相同。
2. 对生成布局检查初始穿透、掉落、柜门开闭和机械臂可达性；对固定种子重置，验证任务判据会在正确动作后触发且不会提前触发。
3. 分开按布局、物体家族和任务切分，防止同一资产变换后的近重复流入训练和测试；日志保存场景配置以及无法生成、不可达或失败的种子。

## 局限与风险

碰撞与接触检查不能证明真机动力学一致；基于语言描述生成任务也不能代替明确定义成功条件。保真与生成速度需按目标任务选型。

### 可编辑资产的留出干预

静态场景通过导入和复位测试后，可按 [3D Coding 综述](../entities/paper-3d-coding-survey.md) 的反事实思路再验一次。例如搬动柜体后，通过已声明的关节接口开关柜门，检查转轴、限位与碰撞体是否仍正确跟随。原状态的画面相似不代表编辑后的交互正确。这是可选验收步骤，不是该综述已经发布的仿真基准。

## 关联页面

- [Hy-World 3](../entities/paper-hy-world-3.md)：背景 3DGS、全局碰撞 mesh 与独立对象网格分离；视觉人工评分不替代机器人场景接触和复位验收。

- [SceneAnything](../entities/paper-sceneanything.md)：测量工具、程序化组件和独立场景盲评分工；100个可下载Blender场景，仍需物性、碰撞和任务重置验收。

- [Nobody](../entities/project-nobody-webgpu.md)：浏览器程序化虚拟人和局部软体物理示例，不是机器人训练仿真器。

- [MoRA-World](../entities/mora-world.md)：OMP单示范生成多布局，48pp平均真机增益仅在作者五任务中。
- [From Parts to Sim](../entities/paper-from-parts-to-sim.md)：生成细网格、刚体link、关节、行为物理先验；USD验证不等于实例精度。
- [Spatial Coding First Exam](../entities/paper-spatial-coding-first-exam.md)：独立Sim2Sim2Sim回放实验，重建误差低不保证规划或任务成功。

- [Martel：持久三维世界生成](../entities/paper-martel.md)：公制场景与可重光照网格可作为视觉资产候选，接触、物性和策略回放需另行验收。

- [GrimoDex：跨本体灵巧操作的机器人使用代理](../entities/paper-grimodex.md)：区分 Bench2Dex 模拟接触与真机抓握证据。
- [RAC-Nav：拥挤环境中的社交导航评测](../entities/paper-rac-nav.md)：验证场景时钟在代理推理等待期间是否继续。
- [SOFT-VLA：无本体测量的软体机器人控制](../entities/paper-soft-vla.md)：软体气动环境中区分模型状态真值与相机及命令输入。
- [GMRM：子空间感知的广义平均反射质量](../entities/paper-gmrm.md)：在任务相关子空间核验模型的反射质量。
- [腱驱平面连续体的残差稳定动力学](../entities/paper-residual-stabilized-continuum-dynamics.md)：验证腱驱软体骨架模拟的残差与动态形状。

- [POKEBOT：用手机与力探针辨识交互物性](../entities/paper-pokebot.md)

- [DriveCache：驾驶视频去噪缓存](../entities/paper-drivecache.md)

- [PhysGaussian](../entities/paper-physgaussian.md)：把高斯表征接入 MPM 以模拟并渲染变形。

- [WorldScape 3.0](../entities/paper-worldscape-3.md)：用版本化白盒场景连接建场、物理与神经呈现；网页查看器不等同于论文运行栈。

- [Scene-Designer](../entities/paper-scene-designer.md)：用同父候选比较与父子改进评价室内布局；设计得分与可交互仿真验收分开。

- [RealMobility-117K](../entities/paper-realmobility-117k.md)：从多状态运动恢复关节，结构验收和物性估计分开。
- [USDCraft v2](../entities/paper-usdcraft-v2.md)：把对象部件的物理类型和连接编成可编辑程序，用 PhysX 动作测试区分仿真稳定与实际可交互。

- [Kiln](../entities/paper-kiln.md)：用顶点预算与局部异步流整理视觉网格；关节、碰撞体及交互行为仍需独立验收。
- [SimSure](../entities/paper-simsure.md)：将可导入、物性交付和针对机器人交互的行为验收分开，保留失败诊断与跨引擎验证口径。
- [CodingDINO](../entities/paper-codingdino.md) — 用执行渲染反馈学习可编辑图形程序；适合作为视觉资产草案，仍需单独校验物理属性。
- [FIRE3D](../entities/paper-fire3d.md) — 用前馈实例分解与批量网格补全取得可编辑几何；导入后仍需碰撞和物理验收。

- [NeoWorld-3](../entities/paper-neoworld-3.md) 与 [NeoWorld-Pro](../entities/paper-neoworld-pro.md) — 分层程序树多视角拟合与单图两级物理优化对照。
- [NeoWorld-10K](../entities/dataset-neoworld-10k.md) 与 [NeoWorld Studio](../entities/neoworld-studio-web.md) — 分开查询可下载资产、许可证和工具开放边界。

- [OneOcean](../entities/paper-oneocean-marine-robotics-benchmark.md)：用同一时空海洋数据产品给多个任务和执行后端提供环境。

- [DemoFoundry](../entities/paper-demofoundry-photorealistic-robot-data.md)：以物理仿真提供动作监督，再用生成渲染补外观；对照仅仿真示范的训练效果。

- [WorldBridge 稀疏参考三维生成](../entities/paper-worldbridge-scattered-views.md) — 从标定参考补出可漫游的 RGB 与点图；物理可用性仍要单独验收。

- [机器人仿真三层](../concepts/robot-simulation-three-layers.md)
- [Query：机器人仿真场景生成路线与物理防泄漏验收](../queries/robot-simulation-scene-generation-routes.md)
- [生成式数据增强](generative-data-augmentation.md)
- [RoboCasa 论文](../entities/paper-notebook-robocasa-large-scale-simulation-of-everyday-task.md)
- [Sim2Real 迁移工作流](sim2real-transfer-workflow.md)

## 参考来源

- [RoboCasa v1 一手资料归档](../../sources/papers/robocasa_scene_generation_reading_arxiv_2406_02523.md)

## 推荐继续阅读

- [RoboCasa v1 原文](https://arxiv.org/html/2406.02523v1)

## 用执行筛查生成的仿真任务

[PhysHow](../entities/paper-physhow.md) 要求机器人静止时不能判成功、闭环专家能完成任务，再用通过筛查的环境评测机器人智能体。应分开报告 500 个生成环境、正式留出评测设置和小样本实机迁移，避免把可解性当通用能力。
