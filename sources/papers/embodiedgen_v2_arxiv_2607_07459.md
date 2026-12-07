# EmbodiedGen V2: An Agentic, Simulation-Ready 3D World Engine for Embodied AI（arXiv:2607.07459）

> 来源归档（ingest）

- **标题：** EmbodiedGen V2: An Agentic, Simulation-Ready 3D World Engine for Embodied AI
- **类型：** paper / sim-ready 3D world engine / embodied simulation
- **arXiv：** <https://arxiv.org/abs/2607.07459>（v3，2026-08-18，共 24 页；HTML：<https://arxiv.org/html/2607.07459>；PDF：<https://arxiv.org/pdf/2607.07459>）
- **项目页：** <https://horizonrobotics.github.io/EmbodiedGen/>
- **文档：** <https://horizonrobotics.github.io/EmbodiedGen/docs/>
- **代码：** <https://github.com/HorizonRobotics/EmbodiedGen>
- **数据集：** <https://huggingface.co/datasets/HorizonRobotics/EmbodiedGenData>
- **机构：** 地平线（Horizon Robotics）、无问芯穹（WuwenAI）
- **作者：** Xinjie Wang, Liu Liu, Taojun Ding, Andrew Choi, Chaodong Huang, Mengao Zhao, Ziang Li, Jackson Jiang, Chunlei Yu, Shengxiang Liu, Wei Xu, Zhizhong Su
- **入库日期：** 2026-12-07
- **核对范围：** 通读 `arXiv:2607.07459v3` 24 页 PDF 全文（`pdftotext` 全 1546 行），覆盖 Abstract、§1 Introduction（含 Fig. 1）、§2.1–§2.6 Methodology（含 Fig. 2–9、Table 1、Algorithm 1、Eq. 1–2）、§3.1–§3.4 Experiments（含 Table 2–5、Fig. 10–12）、§4 Related Work、§5 Conclusion 及 References [1]–[62]；另核对项目页与 GitHub 仓库 HTTP 200 可达状态及本库既有仓库归档。
- **通读：** 已完成
- **一句话说明：** 从 EmbodiedGen V1 工具包升级为面向具身智能的 **sim-ready 3D 世界引擎**：以统一双层表征耦合度量几何、物理有效性与碰撞代理、部件级 affordance、任务级 Scene Graph 与跨模拟器导出（URDF / MJCF / USD），串联模型无关资产生成、自动 affordance 标注、任务驱动世界组装、多房间大场景求解与有状态 Vibe Coding 编辑，并在下游在线 RL 与真机迁移中验证策略提升。

---

## 摘要级要点

- **核心问题：** 现有 3D 生成模型多提供“可视化可用”而非“仿真可执行”资产——缺乏真实尺度、质量/摩擦、流形封闭性与碰撞体；而手工将资产拼装为满足任务与导航约束的物理世界难以规模化。
- **统一 sim-ready 契约与双层表征（§2.1）：**
  - **对象层：** 捆绑带纹理视觉几何、CoACD 凸分解碰撞体、物理属性（尺度、质量、摩擦）与部件级 affordance 标注。
  - **场景层：** 带类型约束的 Scene Graph 定义 `BACKGROUND / CONTEXT / TARGETS / DISTRACTORS / ROBOT` 五类语义角色及 `ON / INSIDE / FLOOR / IN` 空间关系，经物理学稳态沉降落地为可跨模拟器加载的 6-DoF 位姿。
- **五大核心流水线（§2.2–§2.6）：** ① 可插拔（TRELLIS / SAM3D / Hunyuan3D）+ 三级质检重试 + 可变形体扩展的资产管线；② P3-SAM + GPT-5.4 + GraspGen + SAPIEN 仿真验证的 affordance 自动标注；③ 自然语言 → Scene Graph → BFS 布局 → SAPIEN 重力沉降的任务世界生成；④ 基于路由–分层求解–实例规范化的多房间可通行大场景生成；⑤ 基于 Agent–Skill–Harness（$S_t=(G_t,A_t,P_t,H_t)$）的有状态 Vibe Coding 对话式 3D 编辑。
- **关键定量结果（§3.1–§3.4）：**
  - 资产管线（200 held-out assets）：人工接受率 **96.5%**、SAPIEN 抓取碰撞成功率 **98.6%**、单资产平均耗时 **2.6 ± 0.4 min**。
  - Affordance 管线（200 assets）：端到端通过率从 Baseline **31.0%** 提至 **50.0%**（分割通过率 69.5%、语义有效率 99.3%、抓取覆盖率 72.5%，平均耗时 **94 ± 30 s**）。
  - 任务驱动世界（150 worlds，778 object instances，128 类别）：**83.3%** 无需人工修改即可用于下游仿真（在线顺序生成平均 **47.7 ± 5.4 min/world**）。
  - 下游闭环 VLA RL（引用 Choi et al. [6] `arXiv:2603.18532` 与 Choi & Xu [7] `arXiv:2605.11151`）：纯生成环境在线 RL 将 BridgeV2 预训练 $\pi_0$ 仿真成功率从 **9.7% → 79.8%**（完成时间 10 s → 8 s），真机（12 场景 240 trials）成功率从 **21.7% → 75.0%**（动力学失败率 **66.7% → 18.3%**）；离线到在线 RankQ 叠方块（144 trials）真机成功率 **43.1% → 88.9%**。

---

## 核心论文摘录（§2–§4）

### 1) Sim-Ready 3D 资产生成与三级质量门控（§2.2, Fig. 2–3, Table 2）

- **链接：** §2.2、§3.1；Fig. 2–3；Table 2
- **摘录要点：**
  1. **五阶段流水线：**
     - *Input preparation*：文本输入经可插拔文生图（SD3.5 [12] 或 Kolors [13]）生成候选图；图像输入经前景分割（Rembg [14] / SAM [15] / RMBG [16]）；单图部分遮挡输入调用 **3D-Fixer** [5]（以碎片化可见点云作空间锚点，条件化冻结 TRELLIS 做由粗到精在位补全）。
     - *3D generation*：可插拔 **TRELLIS [2] / SAM3D [3] / Hunyuan3D [4]**，同时输出 3DGS 与 mesh。
     - *Geometry refinement & texture baking*：拓扑修复与简化 → **CoACD** [19] 近似凸分解（分解失败时回退原 mesh）→ 自动 UV 展开与可微光栅化，将 3DGS 多视图外观烘焙为显式高分辨率纹理贴图。
     - *Physical property recovery*：VLM 依据多视图渲染与物体类别推断真实世界尺度、质量与摩擦系数区间，统一缩放视觉 mesh、碰撞 mesh 与 3DGS，并将质量/摩擦写入惯性与接触元数据。
     - *Cross-simulator export & deformable extension*：以 **URDF** 为标准中间表征（直连 SAPIEN / PyBullet / Isaac Gym），经格式转换器自动导出 **XML/MJCF**（MuJoCo / Genesis）与 **USD**（Isaac Sim），并在 RoboVerse [26] 中提供在线示例；同一生成与导出链路还扩展至软体/布料网格（Fig. 3 展示 12 件文本生成服装在 Genesis 中运行布料动力学）。
  2. **三级质量门控：** 前景语义/分割完整性检查（文本路径外加图文语义一致性）→ 多视图几何完整性检查（拦截截断、重复体、多余附着物并自动换 seed 重试）→ LAION 美学评分 [18] 过滤，质检标签写入资产文件便于大规模检索过滤。
  3. **Table 2 消融（200 held-out assets，SAM3D + 单 RTX 4090）：**
     - `Full pipeline`：Human Accept. **96.5%**、Collision Success **98.6%**、Time **2.6 ± 0.4 min**、Visual Mesh **1.43 ± 0.63 MB**、Collision Mesh **0.29 ± 0.21 MB**。
     - `w/o Quality checker`：Human Accept. 降至 **91.0%**（-5.5 pt），Time 仅省 0.4 min（2.2 ± 0.4 min）。
     - `w/o Mesh fixing`：Time 暴涨约 **8×**（**21.3 ± 22.8 min**），Visual Mesh 膨胀至 **51.63 ± 25.87 MB**（原始冗余三角面严重拖慢 UV 展开、纹理烘焙与 CoACD）。
     - `w/o Convex decomp.`：碰撞代理退化为完整视觉 mesh（0.29 → **1.45 MB**），非凸表面导致 Collision Success 降至 **96.5%**。
- **对 wiki 的映射：**
  - [EmbodiedGen V2](../../wiki/entities/paper-embodiedgen-v2-sim-ready-world-engine.md) — 核心原理、实验与评测、结论。

### 2) Affordance 自动标注管线（§2.3, §3.2, Fig. 4, Table 3）

- **链接：** §2.3、§3.2；Fig. 4；Table 3
- **摘录要点：**
  1. **功能部件分割：** **P3-SAM** [29] 从 mesh 采样点云分割并投影回面片（face-level），映射至固定颜色调色板；经几何平滑连通合并 + 孤立小碎片重标修正投影噪声，再由 VLM checker（2×3 多视图 RGB 与对齐 part-mask 网格）迭代合并同一功能部件的过分割区域（最多 3 轮；平均部件数从 **5.3 降至 3.6**）。
  2. **部件语义标注：** 使用 **GPT-5.4** [30] 读取物体类别、调色板颜色名与对齐 RGB/mask 渲染，生成 `part name / graspability / grasp scenarios / functional labels / semantic description`，再经 VLM checker 审查修订。
  3. **抓取生成与物理验证：** **GraspGen** [31] 生成带置信度的 6-DoF 候选抓取，绑定所接触部件并在 **SAPIEN** 中执行闭合–抬起–扰动–放下仿真验证，剔除相对夹爪滑移超过 **5 cm** 或 **30°** 的候选抓取。
  4. **Table 3 级联消融（200 assets，单 RTX 4090 + GPT-5.4）：**
     - `Baseline`：Seg Pass **47.0%**、Semantic Validity **98.9%**、Grasp Coverage **66.7%**、Affordance Pass **31.0%**、Runtime **109 ± 45 s**（正文 108.5 ± 45.1 s）。
     - `+ Post-process`：Seg **56.5%**、Semantic **97.3%**、Grasp **74.6%**、Pass **41.0%**、Runtime **105 ± 41 s**。
     - `+ Post-process + VLM merging`：Seg **69.5%**、Semantic **99.3%**、Grasp **72.5%**、Pass **50.0%**（+19.0 pp）、Runtime **94 ± 30 s**（因减少冗余部件，下游语义与抓取仿真总耗时反而更低）。
- **对 wiki 的映射：**
  - [EmbodiedGen V2](../../wiki/entities/paper-embodiedgen-v2-sim-ready-world-engine.md) — 核心原理、实验与评测。

### 3) 任务驱动交互世界与大规模多房间场景（§2.4–§2.5, §3.3, Fig. 5–7, 10–11, Table 4）

- **链接：** §2.4–§2.5、§3.3；Fig. 5–7, 10–11；Table 4
- **摘录要点：**
  1. **任务驱动世界（§2.4）：** 类比影视“绿幕制作”，将任务世界因子分解为背景 + 最小交互前景资产集。LLM 先分解五角色（`ROBOT / BACKGROUND / CONTEXT / TARGETS / DISTRACTORS`）并约束刚体与上下文一致性，二次 LLM 生成浅层单父节点 Scene Graph（`ON / INSIDE / FLOOR / IN`）及物体描述；支持线上 `text3d-cli` 生成与离线库检索；按 BFS 顺序（同级按投影面积从大到小排序）采样位姿，满足支撑谓词 $\text{Support}(B_c(p_c), H_p)=1$、兄弟碰撞 $\text{IoU}=0$ 及机器人前向可达域约束，最后在 SAPIEN 中重力沉降消除残余穿插/悬空，导出标准化配置（Fig. 6 验证同一布局在 Genesis / Isaac Gym / Isaac Sim / MuJoCo / PyBullet / SAPIEN3 六引擎一致加载）。
  2. **Table 4 统计（150 多样化 NL 操作任务，单 RTX 4090 全在线顺序生成）：**
     - 生成 150 个任务世界、778 个物体实例、128 类物体（均值 **5.19** 个交互物体/世界）。
     - 耗时：背景 **25.5 ± 3.5 min**、单物体 **3.6 ± 1.1 min**、单世界总耗时 **47.7 ± 5.4 min**（若复用离线资产库则可降至分钟级）。
     - 单次资产 QA 通过率：Semantic Appearance **76.2%**、Mesh Geometry **75.9%**、Cross-modal Text-to-3D Alignment **91.0%**；平均每个有效资产重试 **1.35** 次。
     - 人工质检免改直接可用率：**83.3%**。Fig. 11 归纳了剩余失败主因：资产侧（粘连多物体、缺失桌腿、多余杯柄）与场景侧（Scene Graph 关系错误如柠檬初始在碗内、物体尺度超出夹爪抓持范围、边缘放置不稳定导致滚落）。
  3. **大规模多房间场景（§2.5, Fig. 7）：** 输出三元组 $S=(R,F,C)$（含门窗连通的房间拓扑 $R$、逐房间可独立寻址家具实例 $F$、房屋级全局坐标系 $C$），克服 V1 全景单 mesh 相机平移受限。经 VLM 任务路由（房间作用域 + 4 档复杂度 $\ell \in \{\text{Minimalist, Simple, Medium, Detail}\}$）→ 改造 Infinigen [34] 为仿真导向分层求解器（抑制不可解析装饰几何并满足连通/可通行重采样）→ 逐实例拆分、批量 CoACD 凸分解、质心归零规范化并导出 URDF/USD，可作为 §2.4 Scene Graph 的 `Background` 节点挂载。
- **对 wiki 的映射：**
  - [EmbodiedGen V2](../../wiki/entities/paper-embodiedgen-v2-sim-ready-world-engine.md) — 核心原理、实验与评测、局限。

### 4) 有状态 Vibe Coding 编辑与下游闭环验证（§2.6, §3.4, Fig. 8–9, 12, Table 1, 5, Algorithm 1）

- **链接：** §2.6、§3.4；Fig. 8–9, 12；Table 1, 5；Algorithm 1
- **摘录要点：**
  1. **Vibe Coding 架构（§2.6）：** 通过 Agent–Skill–Harness 暴露持久演化世界状态 $S_t=(G_t,A_t,P_t,H_t)$（Scene Graph、sim-ready 资产、6-DoF 位姿、对话与技能调用日志）。Table 1 定义四大抽象 9 项技能：Asset grounding（`asset-creator / asset-retrieval / asset-process / asset-converter`）、World composition（`background-creator / room-creator / layout-creator`）、Stateful editing（`spatial-computing`，在分房 2D 平面图画布上复用 Eq. 1 碰撞 IoU 求解 `ON/BESIDE/IN`）、Execution validation（`sim-runner`）。Algorithm 1 执行 Parse–Ground–Invoke–Commit 循环，失败返回结构化诊断且不污染 $S_t$；参考适配器已接通 OpenAI Codex [35] 与 Gemini CLI [36]。
  2. **下游闭环 VLA RL（§3.4, Table 5, Fig. 12）：** 汇总 Choi et al. [6] 与 Choi & Xu [7] 的下游实证：
     - 纯 EmbodiedGen 生成场景在线 RL 微调 BridgeV2 预训练 $\pi_0$ 策略（$\pi_{\text{pre}}$）：仿真 SR **9.7% → 79.8%**，平均完成时间 **10 s → 8 s**。
     - 场景分布扩展 $N=1 \to 50$：OOD SR **53.2% → 77.9%**，ID–OOD 差距从 **41.1 缩至 2.6 个百分点**。
     - 手工场景对比：3 个 SimplerEnv 手工场景训练策略在手工场景达 **96.7%**，迁移至 EmbodiedGen 场景仅 **36.0%**。
     - 真机迁移（12 真实场景、240 trials）：总体任务 SR **21.7% → 75.0%**，动力学失败率 **66.7% → 18.3%**。
     - 离线到在线 RankQ 叠方块（[7]，144 trials）：真机 SR **43.1% → 88.9%**。
- **对 wiki 的映射：**
  - [EmbodiedGen V2](../../wiki/entities/paper-embodiedgen-v2-sim-ready-world-engine.md) — 核心原理、实验与评测、结论。

---

## BibTeX（arXiv）

```bibtex
@misc{wang2026embodiedgenv2,
  title         = {EmbodiedGen V2: An Agentic, Simulation-Ready 3D World Engine for Embodied AI},
  author        = {Xinjie Wang and Liu Liu and Taojun Ding and Andrew Choi and Chaodong Huang and Mengao Zhao and Ziang Li and Jackson Jiang and Chunlei Yu and Shengxiang Liu and Wei Xu and Zhizhong Su},
  year          = {2026},
  eprint        = {2607.07459},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2607.07459}
}
```

## 对 wiki 的映射

- 主实体页：[`wiki/entities/paper-embodiedgen-v2-sim-ready-world-engine.md`](../../wiki/entities/paper-embodiedgen-v2-sim-ready-world-engine.md)
- 代码归档：[`sources/repos/embodiedgen.md`](../repos/embodiedgen.md)
- 数据集归档：[`sources/datasets/embodiedgen-data.md`](../datasets/embodiedgen-data.md)
- 互链：[Generative World Models](../../wiki/methods/generative-world-models.md)、[World-Action Models](../../wiki/concepts/world-action-models.md)、[GigaWorld-1](../../wiki/entities/paper-gigaworld-1-policy-evaluation.md)、[Sim2Real](../../wiki/concepts/sim2real.md)
