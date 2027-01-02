# 真实到仿真（Real2Sim）

**首屏导读**：

- **为谁**：想把真实世界变成能在仿真里训练与评测的资产的人。
- **路径**：Stage 0–5 · "可仿真"判据 → 几何与外观重建 → 物性与关节化补全 → 场景 / episode 孪生 → Real2Sim2Real 闭环 → 前沿与选型。
- **纵深路线**：[Sim2Real 纵深](depth-sim2real.md)的反向补集；也是[运动控制主路线](motion-control.md) L6/L7 仿真资产与评测环节的展开版。

## 按目标选读

<a id="study-guide"></a>

- **起步**　备好多视图相机位姿和独立量过的尺寸。用 [MuJoCo](../wiki/entities/mujoco.md) 分别查看渲染几何与碰撞几何，说明两者怎样影响抓取。
- **任务选读**　按[留出视角检查](#lab-d33)先核对坐标、尺度和重投影（T2）。在仿真里测首次接触偏差，列出漏碰（T3）。要复原可动关节或整段交互再读 Stage 2–3。
- **研究复现**　从可见点拟合走到 [CRISP](../wiki/methods/crisp-real2sim.md) 的接触引导补全。在相同视角、遮挡和计算预算下，加入训练段接触线索能否减少留出轨迹上的穿透？
- **带回主线**　把坐标约定、独立尺度残差和接触误差分表交给 [M09](motion-control.md#module-m09)，注明哪些表面仍不能用于碰撞检查。

## 路线一览

```mermaid
flowchart LR
  S0["<b>Stage 0</b><br/>定位与可仿真判据<br/><em>Real2Sim vs Sim2Real · 三种产物粒度</em>"]
  S1["<b>Stage 1</b><br/>几何与外观重建<br/><em>3DGS / mesh · 接触 vs 光真实感</em>"]
  S2["<b>Stage 2</b><br/>物性与关节化补全<br/><em>碰撞 / 质量摩擦 / 关节 / 接触补全</em>"]
  S3["<b>Stage 3</b><br/>场景 / episode 孪生<br/><em>VLM 编排 · 数字表亲</em>"]
  S4["<b>Stage 4</b><br/>Real2Sim2Real 闭环<br/><em>回训 · real-to-sim 评测 · 真机回放</em>"]
  S5["<b>Stage 5</b><br/>前沿口径与选型<br/><em>像素世界模型 vs 物理孪生</em>"]

  S0 --> S1 --> S2 --> S3 --> S4 --> S5

  classDef stage fill:#142a3a,stroke:#e67e22,stroke-width:2px,color:#fff
  class S0,S1,S2,S3,S4,S5 stage
```

## 这条路径怎么用

- 目标读者是"手上有真机 / 真实场景的图像、视频、点云或交互录像，想把它变成能在仿真里训练策略、批量生成数据、或做可复现评测的资产"的人——主战场是操作场景孪生、人–场景交互重建、可训练视觉环境与仿真评测基础设施
- Real2Sim 解决的是 **"仿真侧资产从哪来"**：它不负责把策略训好（那是 [RL 纵深](depth-rl-locomotion.md)、[模仿学习纵深](depth-imitation-learning.md) 的主题），也不负责把策略搬上真机（那是 [Sim2Real 纵深](depth-sim2real.md) 的主题）；它负责把**真实世界压成物理可信、可回放、可扩增的仿真资产**
- 每个阶段都有前置知识、核心问题、推荐做什么、推荐读什么、学完输出什么

**和主路线的关系：**
- 本路线是主路线 **L6（综合实战 · sim2real 闭环）与 L7（评测 / 数据基础设施）** 里"仿真资产与评测"环节的展开版；不需要先走完 L6 也能单独进入——只要能在一个物理引擎里加载并 rollout 一个场景即可起步
- Stage 1 的接触几何与 [接触操作纵深](depth-contact-manipulation.md) 共享"接触可信"的判据；Stage 3 的人–场景交互与 [动作重定向纵深](depth-motion-retargeting.md)、[动作生成纵深](depth-motion-generation.md) 共享"人体运动进场景"的表征
- 本路线与 [Sim2Real 纵深](depth-sim2real.md) 是**同一条 gap 谱系的两端**：Real2Sim 先在仿真侧把 gap 修小，Sim2Real 残差适配再在真机侧吸收剩下的残差——正交互补，工程上常串联而非二选一（见 [Sim2Real 残差适配 vs Real2Sim 真机回放对比](../wiki/comparisons/sim2real-vs-real2sim-fine-tuning.md)）

---

## Stage 0 定位与"可仿真"判据：先钉死什么叫"能仿真"

**Real2Sim 的第一课不是重建，而是先分清"看起来对"和"仿真里能跑"——大量重建止步于好看的稠密网格，一放进接触求解器就穿透、抖动、悬空。**

### 前置知识
- 会用一个物理引擎（[MuJoCo](../wiki/entities/mujoco.md) 或 [Isaac Lab](../wiki/entities/isaac-gym-isaac-lab.md)）加载并 rollout 一个场景
- 了解 [Sim2Real](../wiki/concepts/sim2real.md) 的 domain gap 概念（本路线是它的资产侧上游）

### 核心问题
- **Real2Sim vs Sim2Real 的分工**：Sim2Real 迁移**策略**、Real2Sim 构造**资产**；二者正交互补，Real2Sim 缩小的恰恰是 Sim2Real 残差适配要在真机上吸收的量
- **"simulation-ready" 的判据**：可碰撞、不自穿透、有质量/摩擦、关节可动、能被策略 rollout——评价口径应含**跟踪失败率 / 仿真吞吐 / real-to-sim 相关性**，而非只比渲染逼真度
- **三种产物粒度**：物体/资产孪生 → 场景孪生 → **episode 孪生**（含执行器、轨迹、接触与任务语义）；粒度越大越贴近"回放 / 评测 / 学策略"叙事
- **gap 的物理根因分层**：几何/URDF → 刚体动力学 → 接触/摩擦 → 执行器四层；资产重建通常聚焦前三层，但 episode 孪生也可辨识执行器与控制响应。与 [Sim2Real Stage 1](depth-sim2real.md) 共享标定结果，不能把执行器按目录排除在 Real2Sim 之外

### 推荐做什么
- 拿一份自己重建的稠密 mesh / 点云丢进物理引擎跑 10 秒，逐条记录穿透、抖动、悬空等"看着对、仿真里废"的失效，形成"可仿真判据 checklist"
- 给自己的目标任务判定需要的产物粒度（物体 / 场景 / episode），并写清各自要保留哪些物理量

### 推荐读什么

- [Awesome-Real2Sim 研究地图](../wiki/entities/real2simhub-awesome-real2sim.md) — 先区分物性孪生、仿真资产、场景、程序和学习式模拟器，再选择对应评测；不把研究地图视作排行榜。
- [Sim2Real](../wiki/concepts/sim2real.md) — Real2Sim 资产与迁移总图的概念枢纽
- [Sim2Real 残差适配 vs Real2Sim 真机回放 vs 真机直接微调](../wiki/comparisons/sim2real-vs-real2sim-fine-tuning.md) — 把 Real2Sim 放进"gap 在哪被消化"的三分谱系
- [物理保真度 ↔ sim2real gap](../wiki/concepts/physics-fidelity-sim2real-gap.md) — 几何/刚体/接触/执行器四层因果
- [CRISP（Contact-guided Real2Sim）](../wiki/methods/crisp-real2sim.md) — "可仿真而非好看"的代表性判据来源（跟踪失败率 55.2%→6.9%）

### 学完输出什么
- 一张"可仿真判据 × 常见失效"对照表
- 能一句话说清 Real2Sim 与 Sim2Real 各改哪一侧、为何正交互补

---

## Stage 1 几何与外观重建：接触动力学 vs 光真实感

**"真实"有两个正交维度：接触动力学可信（能站、能坐、不穿透）和外观光真实感（缩小视觉 domain gap）；先想清瓶颈在哪个维度，再选表示法。**

### 前置知识
- Stage 0 内容
- 了解点云 / mesh / NeRF / 3D Gaussian Splatting（3DGS）的基本表示差异

### 核心问题
- **两条"真实"维度的选型**：[CRISP](../wiki/methods/crisp-real2sim.md) 用**凸平面原语**追求接触动力学可信（脚–地、臀–椅不穿透、可 rollout）；[GS-Playground](../wiki/entities/gs-playground.md) 用批量 **3DGS** 追求外观光真实感（最高约 10⁴ FPS 视觉观测），二者不是竞品而是可串联的两段
- **单目 vs 多视角输入**：CRISP 吃互联网风格单目 RGB 视频；3DGS 重建与 360° 扫描类管线需多视角/相机矩阵
- **混合表示**：splat 背景 + 可碰撞 mesh 前景（[SimFoundry](../wiki/entities/paper-simfoundry-real2sim-scene-generation.md) 的场景表示），兼顾"看得真"与"碰得动"
- **Web 大场景 3DGS 渲染栈**：把重建资产搬上浏览器可视化与调试（[Spark](../wiki/entities/spark-3dgs-renderer.md) / [Aholo Viewer](../wiki/entities/aholo-viewer.md)）

<a id="lab-d33"></a>

### 先排除尺度和坐标错误

从 [M02](motion-control.md#module-m02) 的长度单位与 [M09](motion-control.md#module-m09) 的相机标定开始。选含已知尺寸物体、内参和独立相机位姿的多视图序列。先按视角划分，留出的图像及标注不参与重建、配准、选参或外参修正。

1. 冻结世界系、相机系、手性和深度单位。写清 `T_CW` 把世界点变换到相机系。用控制点核对原点和三条轴，检查变换再求逆能否回到原点。若通过一段已知长度确定尺度，另取独立长度验收。
2. 把重建点变换到留出相机，再按该帧内参和畸变模型投影。仅对可见且深度为正的对应点算像素误差，列出匹配数、丢点率、中位数与 P95。另报独立长度的绝对和相对误差，低像素误差不能排除尺度漂移。
3. **T3 验收**　在冻结的工具接近轨迹上量取仿真首次接触位置与独立测得的参考表面之间的距离，禁止用待测碰撞网格当真值。列出未发生接触的回合，几何和图像误差分表。若超出事先设定的工具间隙预算，先查尺度、外参与碰撞几何，再调摩擦。把场景版本和留出记录交给[建模与数字孪生](depth-robot-modeling-digital-twin.md#lab-d07)及 [M08](motion-control.md#module-m08)。

**研究对照**　固定碰撞几何、抓取器和目标，比较原始外参与仅用拟合视角重新标定的外参，记录未见视角下抓取落点误差。更换重建表示时固定外参。

### 推荐做什么
- 对同一场景分别用"接触优先"（平面原语/碰撞 mesh）与"外观优先"（3DGS）各做一版，对比 rollout 稳定性与视觉逼真度，把瓶颈归到接触还是视觉 gap
- 复现一条端到端"扫描 → 数字孪生 → 仿真训练"的公开管线，记录重建质量对下游策略的影响

### 推荐读什么

- [ReMeDi](../wiki/entities/paper-remedi.md) — 单图金属度条件融合两套 PBR 材质假设，适用于光学材质候选与新光照验证；不是几何、摩擦或质量辨识。

- [R²](../wiki/entities/paper-r2-registration.md) — 共享坐标空间回归与 SVD 配准，为多视图点云几何对齐提供候选方法；独立核对相对位姿与重叠率。
- [LatentSurflo](../wiki/entities/paper-latentsurflo.md) — 单/少视图生成式场景补全；以共享latent采样薄表面，遮挡补全不能当真实碰撞几何。
- [Alchemy3D](../wiki/entities/paper-alchemy3d.md) — 编辑现有资产几何与 PBR 外观形成候选变体；不能用可视网格替代后续物性及碰撞检查。

- [LLScenes](../wiki/entities/paper-llscenes.md) — 显式可编辑 Blender 场景与相机轨迹；静态几何/外观验收不替代碰撞及物性。
- [TTT-Drive](../wiki/entities/paper-ttt-drive.md) — 按同刻几何融合、跨时场景记忆组织街景重建，别把渲染评测当可交互孪生。

- [HABI-12K](../wiki/entities/paper-habi-12k.md) — 在留出室内全景场景中按相机条件与视图预算对比视觉几何；不作为碰撞或接触标定。
- [MEMS-HEC](../wiki/entities/paper-mems-hec.md) — 利用日常动作、多视图与相对位姿图做免标靶手眼标定。
- [3DGS 压缩综述](../wiki/entities/paper-3dgs-compression-survey.md) — 对照剪枝、量化与结构化编码；分开验收视觉渲染、显存和几何。
- [Agentic Geometric Perception](../wiki/entities/paper-agentic-geometric-perception.md)：检查按样本选工具与固定重建流程如何在三维几何上分工，后续物性和碰撞仍须验收。
- [CRISP vs GS-Playground：Real2Sim 路线选型（接触动力学 vs 光真实感）](../wiki/comparisons/crisp-vs-gs-playground-real2sim.md) — 本阶段的核心选型页
- [CRISP（Contact-guided Real2Sim）](../wiki/methods/crisp-real2sim.md) · [GS-Playground](../wiki/entities/gs-playground.md) — 两条维度的代表实现
- [Flexion × Niantic × NVIDIA RGB Sim2Real 管线](../wiki/entities/flexion-niantic-nvidia-rgb-sim2real-pipeline.md) — 360° 扫描 → 3DGS+碰撞 mesh 的 NuRec 数字孪生 → Isaac Lab RGB 导航零样本真机
- [NVIDIA Omniverse NuRec](../wiki/entities/nvidia-nurec.md) — 官方 USDZ 体积与 Isaac / AV 两条重建入口
- [Instant NuRec](../wiki/entities/paper-instant-nurec.md) — 驾驶日志单次前向 3DGS（~1.5 s），作逐场景 NuRec 种子；办公室扫描不要套这条 CLI
- [DGSfM](../wiki/entities/paper-dgsfm.md)：单目深度提供相对尺度、配对过滤与确定性初值，保留显式几何优化；分别验收尺度、相机位姿、精度与完整度。
- [无需全局初值的三维重建](../wiki/entities/paper-initfree-sfm.md)：联合求相机位姿和三维结构不必先得到一套全局位姿初值；前提是学习深度和跨图对应提供足够的度量几何约束。
- [π⁴（Pi4）：4D 场景几何与运动基础模型](../wiki/entities/paper-pi4-4d-scene-geometry-motion.md) — 未标定单图/图集/视频的场景点图、相机尺度、轨迹与动态掩码；作为 Stage 1 感知上游，**不包含**可直接物理仿真的碰撞/物性资产。
- [Jojo4D](../wiki/entities/paper-jojo4d.md) — 同步多机视频 → 鲁棒束调整 → 逐帧点云，用于对照前馈重建和多视角几何校正；不是物理资产导出。
- [4DAnything](../wiki/entities/paper-4danything.md) — 单目视频前馈恢复统一规范高斯、逐帧非刚性形变与相机空间位姿，把慢优化移到离线伪标注生成；输出动态物体表示而非整场景物理/碰撞资产（推理代码 `nathalie000/4DAnything` 与权重入口已公开）。
- [MoGe-4D：双坐标点图的稠密四维重建](../wiki/entities/paper-moge-4d.md) — 从 RGB 恢复相机和物体运动，补充动态感知选型；米制尺度须另验，输出不等于碰撞、惯量和关节资产。
- [FoundationGeo](../wiki/entities/paper-foundationgeo.md) — 单目米制点图先验；按目标镜头验证尺度和边缘，不能把点图当碰撞资产。
- [FoundationFlow](../wiki/entities/paper-foundationflow.md) — 两帧 RGB-D 的米制运动对应，用于动态场景感知；先分别校准深度、相机运动和匹配误差，场景流不是物性资产。
- [C4RT](../wiki/entities/paper-c4rt.md) — RGB 视频的多层光线交点与完整表面时间对应；单视角遮挡补全仅作候选，留出 RGB-D/多视图测量验证后才可制作碰撞资产。
- [CEFFYL](../wiki/entities/paper-ceffyl.md) — 从规范姿态多层点图建立可变形物体跨帧对应，非米制轨迹与仿真资产。
- [World Tracing：单视图多层点图](../wiki/entities/paper-world-tracing.md) — Stage 1 的像素对齐几何先验；遮挡生成不等于实测表面，尺度、碰撞与物性另验。
- [WorldLatent：共享 4D 潜空间](../wiki/entities/paper-worldlatent.md) — 同一模型估几何、合成短片和按深度重渲染；适合读视觉外观/几何对齐的取舍，不替代碰撞与物性建模。
- [Tripo Studio](../wiki/entities/tripo-studio.md) — 将照片变成视觉道具原型，用来对照生成外观与测量几何的差别；实物尺寸、接触及关节仍须另核验。
- [LingBot-Map 2.0](../wiki/entities/paper-lingbot-map-v2.md) — 连续 RGB 的相机轨迹和深度可作场景扫描上游；未知尺度点云仍需度量校准和碰撞资产制作。
- [GenSfM：生成式结构与相机联合恢复](../wiki/entities/paper-gensfm.md) — 2–4 张未标定物体前景视图联合生成 mesh / 3DGS 与相机；论文量化评测采用四视图，适合物体级稀疏重建，不负责碰撞、摩擦和关节化。
- [CUPID：规范物体与相机联合生成](../wiki/entities/paper-cupid-3d.md) — 先采样占据与 UV 对应，再对齐像素特征生成完整物体；不可见面与绝对尺度需另验，应用于 Real2Sim 时补碰撞体与物理属性。
- [SPOON](../wiki/entities/paper-spoon-scene-generation.md) — 以未标定多视图与实例掩码协调组合物体场景布局；共享几何、相机和物体放置需分别验收，碰撞与物性仍属 Stage 2。
- [Atlas Viewfinder：单图空间外扩与 3DGS](../wiki/entities/atlas-world-model.md) — 报告区分已知和估计位姿的深度结果，以及 3DGS 留出视图误差；补全盲区不是实测几何，SPZ 外观不等于网格碰撞。
- [WorldBridge：从离散参考生成可漫游场景](../wiki/entities/paper-worldbridge-scattered-views.md) — 有位姿的参考可来自目标路径外；输出 RGB 与点图，用作视觉补全对照，不作碰撞几何真值。
- [DecomVoxel：三维原生先验引导的原位去噪重建](../wiki/entities/paper-decomvoxel.md) — 遮挡条件下用显式占据/空域锚点补全物体几何及纹理，输出对象与背景网格；物性、碰撞及关节仍属 Stage 2。
- [StructParts](../wiki/entities/paper-structparts.md) — 复用整体先验的部件内/跨部件交替生成；分件可编辑不等于测得真实关节与物性。
- [FIRE3D](../wiki/entities/paper-fire3d.md) — 用单图或视频前馈生成独立带纹理对象与背景；接触稳定性和关节需要后续验收。
- [DepthGS：深度引导高质量表面重建](../wiki/entities/paper-depthgs.md) — 在 PGSR 基础上通过深度差自适应法线约束与跨视角双深度一致性改进静态 mesh 几何；DTU CD 0.51 mm，**不包含**物性 / 碰撞建模，归 Stage 1 而非 Stage 2。
- [COLMAP：SfM / MVS 图像重建](../wiki/entities/colmap.md) — 用注册率与稀疏重投影先检查照片采集质量；相机位姿、点云或网格进入仿真前仍须做米制对齐与碰撞建模。
- [visloc-rs：SfM → 3DGS → mesh 的 Rust 重建链](../wiki/entities/visloc-rs.md) — Stage 1 视觉几何/外观上游：照片注册、可重用 COLMAP 模型、wgpu 3DGS 和 mesh；不自动附带接触物性或关节化。
- [i3dGS](../wiki/entities/paper-i3dgs-immediate-3dgs-unordered.md) — 乱序 RGB 照片流 **即时** 3DGS 重建 + 全局回环（SIGGRAPH 2026；GraphDeco 官方代码已开源）；漫游捕获 / 补拍混采的上游，不含碰撞 mesh
- [Skyfall-GS](../wiki/entities/paper-skyfall-gs.md) — **卫星影像** → city-block 可漫游 3DGS（ECCV 2026；Stage 1 伪深度 + Stage 2 IDU/FlowEdit；Apache 2.0 已开源）；远程城市几何锚定，非街景 COLMAP
- [Spark vs Aholo：Web 大场景 3DGS 渲染选型](../wiki/comparisons/spark-vs-aholo-web-3dgs-renderers.md) — 重建资产的浏览器可视化栈
- [4K4World：4K 前馈三维高斯泼溅重建](../wiki/entities/paper-4k4world.md) — 高分辨率前馈 3DGS 场景重建路线
- [LoopMap：循环前馈 Transformer 的运动恢复结构](../wiki/entities/paper-loopmap.md) — 保留原始图像证据并以共享权重多轮修正隐状态的前馈 SfM 重建器

### 学完输出什么
- 一份独立尺寸与留出视角检查表、接触位置误差和表示法选型记录。
- 能说清接触几何 gap 与视觉外观 gap 的对策为何不能互相替代

---

## Stage 2 物性、接触与关节化补全：从"看得见"到"能碰撞"

**几何只是骨架；要能仿真还得补上碰撞体、质量摩擦、关节自由度，并把遮挡处缺的支撑面补回来——这一层决定资产"能不能被策略碰"。**

### 前置知识
- Stage 1 内容
- 了解碰撞体近似（凸分解）、6D 位姿估计与关节（articulation）建模的基本概念

### 核心问题
- **从几何到物理**：碰撞体分解（如 CoACD）、质量/摩擦标注（VLM 查询）、6D 位姿精化（FoundationPose 类）、导出前的穿透消解（如 PyBullet 内消解）——[SimFoundry](../wiki/entities/paper-simfoundry-real2sim-scene-generation.md) 的 Generation 阶段是完整参考
- **关节化推断**：橱柜/抽屉/门等需推断**关节轴与限位**，把静态 mesh 变成可开合的铰接资产
- **接触引导的遮挡补全**：交互时大量结构不可见（如被人挡住的椅面）；[CRISP](../wiki/methods/crisp-real2sim.md) 用**人–场景接触**推断被挡支撑面，避免"看起来对、仿真里悬空/穿透"
- **Sim-ready 资产生成（而非逐件手搓）**：[PhysX-Omni](../wiki/entities/physx-omni.md) 统一生成刚体/可变形/关节化 sim-ready 资产；[Articraft](../wiki/entities/articraft.md) 用 agentic 程序化回路 + 编译/验证反馈生成带关节限位与 PBR 的对象
- **物理一致性作为过滤器**：CRISP 用 [RL](../wiki/methods/reinforcement-learning.md) 人形控制器把"人 + 场景"压到物理可行域，把 geometry–control 绑在一起，物理不可行的重建会在 rollout 中暴露

### 推荐做什么
- 给一个重建物体补齐"碰撞体 + 质量 + 摩擦 + 关节限位"四件套，在物理引擎里验证抓取/开合不穿透
- 复现一次接触引导补全（如坐姿推断椅面），对比补全前后"能否坐稳/站起"

### 推荐读什么

- [FunREC](../wiki/entities/paper-sa-2604-05621-funrec-reconstructing-functional-3d-scenes-from.md) — 从交互视频估计活动件关节，再对独立部件和背景融合几何。
- [MeGAS](../wiki/entities/paper-megas-2606-23455.md) — 把可编辑热边界与相变本构引入动态高斯；将渲染、仿真参考和实物材料测量分开。
- [RealMobility-117K](../wiki/entities/paper-realmobility-117k.md) — 跨状态视频对齐提取可动关节，人工验收结构，物性估计仍需真实校准。

- [USDCraft v2](../wiki/entities/paper-usdcraft-v2.md)：部件级物理类型与耦合、生成规则复用以及动作验收；不是单用视觉相似度判断资产质量。
- [chemlab-assets](../wiki/entities/chemlab-assets.md) — 零件级关节、行为契约与可操作仿真资产。
- [SimFoundry（模块化 Real2Sim 场景生成）](../wiki/entities/paper-simfoundry-real2sim-scene-generation.md) — Extraction/Generation/Augmentation 三阶段，物性与关节化的完整工程参考
- [SimSure](../wiki/entities/paper-simsure.md) — 通过接触物理和行为门槛检验并修复刚体、铰接 3D 资产（`sjauhri/simsure` 已开源）
- [Demo2Skill](../wiki/entities/paper-demo2skill.md) — 从第一视角示范重建可互动机构，用抓握和物体终态检验模型；公开实现覆盖仿真轨迹合成，不等于真机全流程复现。
- [Kiln](../wiki/entities/paper-kiln.md) — 在空间锚点上用异步流匹配生成或局部重构结构化三角/原生四边形网格（几何资产上限对照）
- [NeoWorld-Pro](../wiki/entities/paper-neoworld-pro.md)、[NeoWorld-3](../wiki/entities/paper-neoworld-3.md) 与 [NeoWorld-10K](../wiki/entities/dataset-neoworld-10k.md) — 用单体关节、场景碰撞和实际发布资产分层验收；物性估计不等于实测。
- [CRISP（Contact-guided Real2Sim）](../wiki/methods/crisp-real2sim.md) — 接触引导遮挡补全 + RL 物理一致性闭环
- [PhysX-Omni](../wiki/entities/physx-omni.md) · [Articraft](../wiki/entities/articraft.md) — sim-ready 资产的生成式与 agentic 程序化两条路线
- [Sand3D](../wiki/entities/sand3d.md) — 从可编辑程序取得物件几何、关节初稿和 Nature 静态场景资产；用导出追踪核对构型，再单独补碰撞、惯量与物理属性。
- [光轮 SimReady](../wiki/entities/lightwheel-simready.md) — OpenUSD 物理准确仿真资产体系与资产库（自报 2,000+ 件，部分 CC BY-NC 开源）
- [NVIDIA SimReady Central](../wiki/entities/nvidia-simready-central.md) — Stage 2 可复用 OpenUSD 资产发现、profile 验证和 Isaac Sim/PhysX benchmark 的工程入口；与光轮资产体系区分
- [NeuIDO（视觉到连续材料本构算子）](../wiki/entities/paper-neuido-neural-intrinsic-dynamics-operator.md) — Stage 2 软体/颗粒物性辨识：视频对齐共享弹塑性函数并接入可微 MPM；**不解决**刚体关节化或完整接触资产生成，代码发布尚不完整。
- [接触操作纵深](depth-contact-manipulation.md) — "接触可信"判据的任务侧邻接路线

### 学完输出什么
- 一份把重建几何升级为可仿真资产的"物性/关节化补全 checklist"
- 能解释为什么"稠密 mesh 直接进引擎"往往产生伪碰撞，以及接触补全解决了什么

---

## Stage 3 场景 / episode 孪生与数字表亲：从单物体到可回放交互

**单个可碰撞物体还不是任务；要么拼成整场景、要么把真机交互录像复现成可回放 episode，并沿语义扩增出成千上万个"数字表亲"来喂训练。**

### 前置知识
- Stage 2 内容
- 了解 [VLM 与 VLA 的区别](../wiki/comparisons/vlm-vln-vla-vlx-world-model-taxonomy.md)，以及 VLM 在场景理解/物性标注/任务提议中的角色

### 核心问题
- **场景孪生 vs episode 孪生**：[SimFoundry](../wiki/entities/paper-simfoundry-real2sim-scene-generation.md) 从单段视频重建 **sim-ready 场景**；[Agentic Real2Sim](../wiki/entities/paper-agentic-real2sim.md) 把真机交互录像复现成 **MuJoCo episode 孪生**（含执行器/轨迹/接触/任务）
- **单图组合式场景生成**：[DistScene](../wiki/entities/paper-distscene.md) 联合生成环境与独立物体，并展示导入导航模拟器的例子；论文评测聚焦几何质量，代码 / checkpoint / 数据集仍待发布，物理可用性需单独验证
- **VLM-agent 编排的解耦设计**：agent 只做物体发现、关键帧、mask/tracking critic 等 **schema 约束决策**，几何与抓取 sweep 走**确定性工具**——因此开源 31B 与闭源大模型回放成功接近、成本差约一个数量级
- **数字表亲（digital cousins）作为可控域随机化**：object/scene/task cousins 是**保 affordance 的语义变体**，不是简单 pose 噪声；SimFoundry 报告三者分别约 +17%/+21%/+40% 平均任务成功率增益——把 Real2Sim 从"复刻一个场景"扩到"批量生产可训练场景"
- **人–场景交互的生成 vs 重建**：[CRISP](../wiki/methods/crisp-real2sim.md) 从视频**后向重建**可仿真人形运动；[COINS](../wiki/entities/paper-coins-compositional-human-scene-interaction.md) 按语义**前向合成**静态交互；[DIMOS](../wiki/entities/paper-dimos-human-scene-motion-synthesis.md) 用 RL 潜空间正向合成室内坐/躺/走——互补的"重建 vs 生成"

### 推荐做什么
- 从一段真机操作录像出发，跑一遍"物体发现 → 分割/位姿 → 物性 → 场景装载 → 仿真内抓取修复"，产出一个可回放 episode
- 用 object/scene/task cousins 对一个基础场景做一次可控扩增，验证 held-out 物体/布局上的泛化

### 推荐读什么
- [ExecWorld：演示回放与探测任务共同校验仿真孪生](../wiki/entities/paper-execworld.md) — 把视觉残差、物理有效性和任务约束分开；V2WScore 不是实机成功率。

- [Scene-Designer：室内场景编辑与比较](../wiki/entities/paper-scene-designer.md) — 布局生成对照：以候选场景的相对质量训练编辑器；这不是从实景重建，动力学与闭环任务仍需另验。

- [Proxy2Policy](../wiki/entities/paper-proxy2policy.md) — 把交互物理与渲染外观拆给两份代理场景，合成训练数据。
- [MirrorLife](../wiki/entities/mirrorlife.md) — 人工制作家庭 UE 交互原型与独立资产/动作回放；区分静态网格、局部物理回归及未发布的训练闭环。
- [Query：机器人仿真场景生成有哪些路线？如何验收物理可用性与防泄漏切分](../wiki/queries/robot-simulation-scene-generation-routes.md) — 从单景重建到多场景生成的物理可碰撞验收与切分边界
- [ActMirror](../wiki/entities/paper-actmirror.md) — 手物联合拟合、独立 Episode 读回与资产编辑；物性和机器人抓法需另配置。
- [Agentic Real2Sim（VLM Agent 编排的物理 Real2Sim）](../wiki/entities/paper-agentic-real2sim.md) — episode 孪生 + 可换 VLM 后端 + 确定性工具解耦
- [SimFoundry](../wiki/entities/paper-simfoundry-real2sim-scene-generation.md) — 场景孪生 + 三类数字表亲的完整增扩管线
- [SceneAgent](../wiki/entities/paper-sceneagent-real2sim-capture-physics.md) — 3DGS/摄影测量/LiDAR → 预测物理 USD + **digital sisters** + demonstration factory（Harvard；代码待发布）
- [FAB](../wiki/entities/paper-fab.md) — 单目视频的人体与静态场景联合尺度对齐、接触及G1轨迹生成；仅仿真跟踪验证。
- [RoboSkills：机器人 Agent / Real2Sim 工作流](../wiki/entities/roboskills.md) — 官方视频重建→物理仿真工具链，按工具阶段核查 SAM/MoGe/HaWoR/CoACD/MuJoCo；与单篇 Real2Sim 算法论文分工不同。
- [LiteReality-Agent](../wiki/entities/litereality-agent.md) — RGB-D 房间扫描改写为可编辑的场景程序，区分静态、自由与关节物体；导入 MuJoCo 不等于任务/真实动力学验证。
- [CodingDINO](../wiki/entities/paper-codingdino.md) — 由图像或视频生成可编辑 Three.js / Blender 程序；适合做视觉资产草案，碰撞、关节及物性仍须另验。
- [Apollo World](../wiki/entities/paper-apollo-world.md) — 驾驶对照：路段级高斯孪生加反应式交通，以相机和 LiDAR 合成观测接入连续驾驶闭环。
- [RoboUniverse-10K](../wiki/entities/paper-robouniverse-10k.md) — 将真实视频扩展成可复位、独立 QA 验证的 10,807 个物理任务，支持留出评测和后训练。
- [COINS](../wiki/entities/paper-coins-compositional-human-scene-interaction.md) · [DIMOS](../wiki/entities/paper-dimos-human-scene-motion-synthesis.md) — 人–场景交互的正向合成对照
- [动作生成纵深](depth-motion-generation.md) · [动作重定向纵深](depth-motion-retargeting.md) — "人体运动进场景"的表征邻接路线
- [RoboSimReady：编码智能体从实景观测构建仿真资产评测](../wiki/entities/paper-robosimready.md) — 横跨 MuJoCo 与 Isaac Sim 检验编码智能体根据房间/物体观测提交原生仿真资产的可交互性
- [JoyAI-Sim：具身数据金字塔的仿真双向转换工具链](../wiki/entities/paper-joyai-sim.md) — 经校准仿真双向打通真机任务数字孪生、第一人称演示约束转换与策略评测

### 学完输出什么
- 一个从真机录像复现的可回放 episode，或一套带数字表亲的场景
- 能说清场景孪生与 episode 孪生保留的物理量差异，以及为什么 agent 只做 schema 决策就够

---

## Stage 4 Real2Sim2Real 闭环：回训、real-to-sim 评测与真机回放

**重建资产的价值在于"回到仿真里被用"——用来训练可迁移策略、做可复现评测、或作为反修仿真的数据源；三条下游用途各自闭合一个环。**

### 前置知识
- Stage 3 内容
- 了解仿真训练策略再迁真机的基本闭环（可先读 [Sim2Real 纵深](depth-sim2real.md) Stage 0–2）

### 核心问题
- **用途 A · 回仿真训练策略再迁真机**：在重建场景/数字表亲上训练并零样本部署——[Flexion 管线](../wiki/entities/flexion-niantic-nvidia-rgb-sim2real-pipeline.md) 的 RGB 导航、[VIRAL](../wiki/entities/paper-viral-humanoid-visual-sim2real.md) 的视觉 loco-manipulation、SimFoundry 的 sim-to-real 操作训练（YAM/DROID 近 99–100%）；[PRISM](../wiki/entities/paper-prism-real2sim2real.md) 用 **V2V counterfactual + 接触锚定 Real2Sim** 从 4 条真人视频扩成 G1 **深度+摇杆** pick–carry–drop（arXiv:2609.38172）
- **用途 B · real-to-sim 策略评测基础设施**：把可信仿真当**可扩展闭环评测**，用 real-to-sim 相关性把模型迭代从墙钟瓶颈转成算力瓶颈（[仿真评测基础设施](../wiki/concepts/simulation-evaluation-infrastructure.md)）；SimFoundry 报告仿真↔真机均值 **Pearson 0.911 / MMRV 0.018**；口径要清楚"可复现性 ↔ 代表性"的取舍（[Sim vs Real 评测 gap](../wiki/concepts/sim-vs-real-eval-gap.md)）；产业侧参照 [Genesis World 1.0](../wiki/entities/genesis-world-10.md)
- **用途 C · Real2Sim 真机回放作为"最后一公里"微调路线**：不在真机上训练，用真机数据反修仿真后回训策略，真机零探索风险（[Sim2Real 残差适配 vs Real2Sim 真机回放对比](../wiki/comparisons/sim2real-vs-real2sim-fine-tuning.md)）
- **闭环观**：Real2Sim 先在仿真侧把 gap 修小 → 仿真里重训 → Sim2Real 残差适配在真机侧吸收剩余残差；三者在"gap 在哪被消化"这条轴上是连续谱

### 推荐做什么
- 在一个重建场景上训一个纯 RGB 策略并做一次零样本真机（或跨仿真器 sim2sim）验证，记录重建质量对成功率的影响
- 复算一次 real-to-sim 评测：把若干 checkpoint 的仿真成功率与真机成绩做 Pearson/MMRV，判断"先在 sim 里筛 checkpoint"是否可信

### 推荐读什么

- [RoboSimStudio](../wiki/entities/robosimstudio.md) — 手机视频到可编辑的多求解器仿真，真机失败反修支撑约束；复用接触日志前按 episode/step 检查 reset 边界，冻结 free/lockstep 时钟条件。

- [Litchi World](../wiki/entities/paper-litchi-world.md) — 跨尺度任务契约、人反馈扩展物理模型族、实测残差校准；75任务复用和三项冻结策略真机测试，核心源码尚未开放。

- [CoSiT](../wiki/entities/paper-cosit.md) — 物理代理与视频渲染解耦，冻结策略仅迁移试错上下文；真机每条件一次。
- [Metamorphysics](../wiki/entities/paper-metamorphysics.md) — 并行策略预演、数字孪生和半速真机重放；训练吞吐另行度量。
- [DISCOVERSE](../wiki/entities/paper-sa-2507-21981-discoverse-efficient-robot-simulation-in-complex.md) — 在同一真机评测中比较仿真采样、图像增强与动作策略。
- [Real2SimLab](../wiki/entities/paper-real2simlab.md) — 以可执行仿真程序为共通交付物，连接数据重建、冻结重跑和原生评分。
- [RIFT](../wiki/entities/paper-rift-interactive-world-reconstruction.md) — 用单张室内照片检验重建场景的几何、渲染、关节运动与接触操作保真度（`JunhaoWu7/RIFT` 已开源）
- [SimScale](../wiki/entities/paper-simscale-agentic.md) — 用智能体按类别资产生成器与单条仿真示范扩展双臂训练数据并迁移至真机（`ARISE-Initiative/simscale` 已开源）
- [Real2Worlds2Real](../wiki/entities/paper-real2worlds2real.md) — 对照数字表亲多样性、有限真实示范与孪生内残差精炼，区分未见仿真场景与真机结果。
- [Narcissus](../wiki/entities/paper-narcissus.md) — 分离快速物理和离线光学，用同一 YAM 工位的真机日志校准，再冻结控制器验收未见拼板布局。
- [WMsysID](../wiki/entities/paper-wmsysid.md) — 用独立的 MK1 真机日志拟合动力学参数，按辨识不确定度筛选需要调整的 DR 范围，再回仿真微调策略。
- [ShadowMimic](../wiki/entities/paper-shadowmimic.md) — 复用冻结 44 维本体预测器 $F_0$，从 50 Hz 机载日志无 rollout 盲辨识 147 参数等效执行器映射，并用 1-bit 组别位混合名义域做离线 R2S 重训（`PoirotJin/ShadowMimic` MIT 源码已开源）。
- [General Instinct UMI2Sim2Real](../wiki/entities/general-instinct-umi2sim2real.md) — 用 UMI 留出示范的终态匹配验收物理工位，再训练特权教师并蒸馏。
- [TensorOrbit](../wiki/entities/tensororbit.md) — 不先重建显式孪生；用动作条件预测迭代控制程序，并把真机成功率与建场、学习和执行耗时分开核对。
- [仿真评测基础设施](../wiki/concepts/simulation-evaluation-infrastructure.md) · [Sim vs Real 评测 gap](../wiki/concepts/sim-vs-real-eval-gap.md) — real-to-sim 评测的方法与口径
- [SIMPLER / SimplerEnv](../wiki/entities/paper-simplerenv-real2sim-eval.md) — 确立 real-to-sim 评测范式：对齐控制与视觉 gap 后免建 digital twin，仿真成功率与 Google Robot / Bridge WidowX 真机强相关
- [SimFoundry](../wiki/entities/paper-simfoundry-real2sim-scene-generation.md) — 同一套资产既评测又训练的闭环样本
- [E2S2H：第一视角到物理验证的人形 VLA 示范](../wiki/entities/paper-ego2sim2humanoid.md) — 逐 episode 真实场景重建 + 戴帽接触带抓取/全身重定向 + 物理 rollout 筛选，沿接受轨迹渲染机器人视图与 78-D 动作；G1 举瓶 9/20、戴帽 5/20（作者报告）。
- [Flexion RGB Sim2Real 管线](../wiki/entities/flexion-niantic-nvidia-rgb-sim2real-pipeline.md) · [VIRAL](../wiki/entities/paper-viral-humanoid-visual-sim2real.md) — 重建/渲染场景训练的视觉策略零样本落地
- [具身大模型评测基准选型闭环](../wiki/queries/embodied-eval-benchmark-selection-loop.md) — real-to-sim 评测在整套基准栈中的位置
- [SpatialRT：解耦物理与相机渲染的具身仿真](../wiki/entities/paper-spatialrt.md) — 跨环境共享静态场景缓存以显著加速写实具身仿真闭环吞吐
- [RobotArena∞ 360：开放世界机器人仿真与智能体评分](../wiki/entities/paper-robotarena-infinity-360.md) — 将实景照片转为可交互仿真任务并以确定性物理状态评分刻画中间进展

### 学完输出什么
- 一份"重建资产 → 训练 / 评测 / 回放"三用途的选型记录
- 能定位一次评测结论能否外推真机（评测 gap 属于可复现性代价还是重建失真）

---

## Stage 5 前沿、口径与选型：像素世界模型 vs 物理孪生

### 前置知识
- Stage 4 内容

**方向 A：像素世界模型 vs 物理引擎孪生**
- [TensorAxiom](../wiki/entities/tensoraxiom.md) — 代理模型直接预测物理场，区别于视频预测和刚体引擎；当前报告仍需任务微调，须单独验收接触动力学与闭环策略。
- [仿真为何重新成为机器人训练场](../wiki/overview/embodied-epoch-simulation-comeback.md) — 从自动建场、物理建模、交互评测和训练系统四层拆解仿真回潮的可信度边界
- [视频即仿真（Video-as-Simulation）](../wiki/concepts/video-as-simulation.md) 用交互式视频预测器代替刚体引擎做像素级反事实演练，与本路线的**物理引擎孪生**是两条不同范式；[Agentic Real2Sim](../wiki/entities/paper-agentic-real2sim.md) 的产物是**物理引擎 episode**，不是像素 rollout——勿混谈（范式边界对照：[视频生成工作流 vs 交互式世界模型](../wiki/comparisons/video-generation-workflow-vs-interactive-world-models.md)）
- [Vedder：机器人学习的最后一项研究议程](../wiki/entities/article-vedder-end-of-robot-learning.md) 用同初态复位、接触可信度与迁移验收对照真机、学习型模拟器和传统物理引擎。它是研究观点，不是统一评测排名。
- [WorldScape 3.0：实景约束智能体世界模型](../wiki/entities/paper-worldscape-3.md) — 清华/Manifold AI 等探索实景约束下的开放式交互智能体世界模型（arXiv:2612.15307）

**方向 B：三组核心选型**
- 接触动力学 vs 光真实感：[CRISP vs GS-Playground](../wiki/comparisons/crisp-vs-gs-playground-real2sim.md)（可串联）
- 场景孪生 vs episode 孪生：[SimFoundry](../wiki/entities/paper-simfoundry-real2sim-scene-generation.md)（场景+cousins+Pearson/MMRV）vs [Agentic Real2Sim](../wiki/entities/paper-agentic-real2sim.md)（episode twin+VLM 编排+回放成功）
- gap 在仿真侧还是真机侧消化：[Real2Sim 真机回放 vs 残差适配 vs 直接微调](../wiki/comparisons/sim2real-vs-real2sim-fine-tuning.md)

**方向 C：成熟度与开源边界**
- [Martel：持久三维世界生成](../wiki/entities/paper-martel.md) — 用显式几何和可重光照网格对照视图生成路线。报告展示了场景生成与编辑，接触和策略回放仍需单独验收。
- **Agentic Real2Sim 已开源转换管线**（[官方源码](https://github.com/agentic-real2sim/agentic_real2sim)），但仍依赖独立权重、GPU 与多个环境；[SimFoundry](../wiki/entities/paper-simfoundry-real2sim-scene-generation.md) 已 **部分开源**（[NVlabs/SimFoundry](https://github.com/NVlabs/SimFoundry)：A/B 重建与 cousins 可跑，论文级训练/评测未随仓）。[CRISP](../wiki/methods/crisp-real2sim.md) / [Articraft](../wiki/entities/articraft.md) / [PhysX-Omni](../wiki/entities/physx-omni.md) 有公开代码或数据——选型前务必先核查开源状态与可复现边界

**方向 D：与整机栈汇合**
- Real2Sim 资产/评测在 [VLA 纵深](depth-vla.md)、[BFM 纵深](depth-bfm.md)、[WAM 纵深](depth-wam.md) 与 [Sim2Real 纵深](depth-sim2real.md) 中的位置；重建的可训练环境是整机栈数据与评测层的一块拼图

---

## 快速入口汇总

| 阶段 | 核心问题 | 知识页入口 |
|------|---------|-----------|
| Stage 0 | 定位与可仿真判据 | [Sim2Real 残差适配 vs Real2Sim 真机回放](../wiki/comparisons/sim2real-vs-real2sim-fine-tuning.md) |
| Stage 1 | 几何与外观重建 | [CRISP vs GS-Playground（Real2Sim）](../wiki/comparisons/crisp-vs-gs-playground-real2sim.md) |
| Stage 2 | 物性与关节化补全 | [SimFoundry](../wiki/entities/paper-simfoundry-real2sim-scene-generation.md) |
| Stage 3 | 场景 / episode 孪生与数字表亲 | [Agentic Real2Sim](../wiki/entities/paper-agentic-real2sim.md) |
| Stage 4 | Real2Sim2Real 闭环与评测 | [仿真评测基础设施](../wiki/concepts/simulation-evaluation-infrastructure.md) |
| Stage 5 | 前沿口径与选型 | [视频即仿真](../wiki/concepts/video-as-simulation.md) |

## 和其他页面的关系

- 完整成长路线参考：[主路线：运动控制 → 物理智能全栈成长路线](motion-control.md)（本路线是 L6/L7 仿真资产与评测环节的展开版）
- 姊妹路线：[Sim2Real（域差画像 → 执行器对齐 → 鲁棒训练 → 真机部署）](depth-sim2real.md) — 本路线的**反向补集**；Real2Sim 修仿真侧资产，Sim2Real 迁移到真机，工程上常串联
- 相关纵深路线（按主题邻近，完整目录见 [路线总览](motion-control.md#depth-optional-index)）：
  - [Sim2Real](depth-sim2real.md) — 反向补集；工程上常串联
  - [机器人建模与数字孪生](depth-robot-modeling-digital-twin.md) — 正向 CAD→仿真本体建模镜像路线，在 OpenUSD/SimReady 场景拼装处与本路线汇合
  - [具身数据](depth-embodied-data.md) — 仿真侧资产供给，在扩增阶段汇合
  - [具身测评](depth-embodied-eval.md) — 孪生场景用来回训和评测
  - [智能体机器人（Agentic Robotics）](depth-agentic-robotics.md) — 为 Stage 4 智能体造环境（SceneSmith / SAGE / RoboSimStudio）与离线排练提供场景孪生支撑
  - [接触操作](depth-contact-manipulation.md) — 「接触可信」判据的任务侧

## 参考来源

- [CRISP（Real2Sim 方法页）](../wiki/methods/crisp-real2sim.md) 与 [CRISP（ICLR 2026）论文](https://arxiv.org/abs/2512.14696)
- [SimFoundry](../wiki/entities/paper-simfoundry-real2sim-scene-generation.md) 与 [SimFoundry: Modular and Automated Scene Generation for Policy Learning and Evaluation](https://arxiv.org/abs/2606.28276)
- [Agentic Real2Sim](../wiki/entities/paper-agentic-real2sim.md) 与 [Agentic Real2Sim: Physics-based World Modeling with Vision-Language Agents](https://arxiv.org/abs/2607.19190)
- [CRISP vs GS-Playground（Real2Sim）](../wiki/comparisons/crisp-vs-gs-playground-real2sim.md) 与 [gs_playground.md 仓库](https://github.com/discoverse-dev/gs_playground)
- [Sim2Real 残差适配 vs Real2Sim 真机回放对比](../wiki/comparisons/sim2real-vs-real2sim-fine-tuning.md)
- [Flexion × Niantic × NVIDIA RGB Sim2Real 管线](../wiki/entities/flexion-niantic-nvidia-rgb-sim2real-pipeline.md) 与 [Niantic Spatial, Flexion, and NVIDIA: Closing the Sim2Real Gap for Humanoids](https://flexion.ai/news/niantic-spatial-flexion-and-nvidia-closing-the-sim2real-gap-for-humanoids)
- [仿真评测基础设施](../wiki/concepts/simulation-evaluation-infrastructure.md) 与 [Sim vs Real 评测 gap](../wiki/concepts/sim-vs-real-eval-gap.md)
