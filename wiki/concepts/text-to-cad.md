---
type: concept
tags: [cad, generative-ai, hardware, design, api, manufacturing, llm, robotics]
status: complete
date: 2026-05-14
updated: 2026-12-31
related:
  - ../entities/paper-cadflow.md
  - ../entities/paper-parametric-cad-bench-v3.md
  - ../entities/urdf-studio.md
  - ../entities/atom01-hardware.md
  - ../entities/articraft.md
  - ../entities/img2threejs.md
  - ../entities/3dgenstudio.md
  - ../entities/anatomy-skill.md
  - ../entities/comfyui.md
  - ../entities/gencad.md
  - ../entities/gencad-3d.md
  - ../entities/paper-pointer-cad-v2.md
  - ../entities/cad-skills.md
  - ../entities/multi-agent-cad.md
  - ../entities/cad-1000-hours-dataset.md
  - ../entities/freecad-mcp.md
  - ../entities/openscad.md
  - ../entities/nvidia-usd-brep-smlib.md
  - ../entities/zero-to-cad.md
  - ../entities/sculta.md
  - ./sim2real.md
sources:
  - ../../sources/sites/text-to-cad-tools.md
  - ../../sources/repos/earthtojake-text-to-cad.md
  - ../../sources/repos/multi-agent-cad.md
  - ../../sources/repos/img2threejs.md
  - ../../sources/repos/freecad-mcp.md
  - ../../sources/repos/3dgenstudio.md
  - ../../sources/repos/anatomy.md
  - ../../sources/sites/anatomy.md
  - ../../sources/sites/3dgenstudio-com.md
  - ../../sources/repos/comfyui.md
  - ../../sources/papers/gencad_arxiv_2409_16294.md
  - ../../sources/papers/gencad3d_arxiv_2509_15246.md
  - ../../sources/papers/pointer_cad_v2_arxiv_2606_29301.md
  - ../../sources/papers/zero_to_cad_arxiv_2604_24479.md
  - ../../sources/models/zero-to-cad-qwen3-vl-2b.md
  - ../../sources/datasets/zero-to-cad-100k.md
  - ../../sources/blogs/wechat_poisson_ratio_ai_cad_2026_roundup_2026-12-30.md
summary: "文字生成 CAD 已从纯研究演示进入可用早期：适合概念件与参数化初稿，复杂装配与生产级 DFM 仍依赖专业 CAD；机器人方向更稳的是 LLM + CadQuery/OpenSCAD 参数化脚本再导出 STEP。"
original:
  - ../../sources/papers/gencad_arxiv_2409_16294.md
  - ../../sources/papers/gencad3d_arxiv_2509_15246.md
  - ../../sources/papers/pointer_cad_v2_arxiv_2606_29301.md
  - ../../sources/papers/zero_to_cad_arxiv_2604_24479.md
  - ../../sources/sites/text-to-cad-tools.md
---

# 文字生成 CAD（Text-to-CAD）

**文字生成 CAD** 指用**自然语言提示**或**对话式代理**，自动生成或迭代**可编辑的 CAD 几何**（常见为 **B-rep** 实体），并通常导出 **STEP**、**STL**、**DXF** 等交换格式；其工程目标偏向**加工、公差与装配**，而不是仅输出可视化网格。

## 一句话定义

**文字生成 CAD（Text-to-CAD）**：指以自然语言或多模态视觉提示驱动生成可参数化编辑的工业几何（B-rep / CadQuery / OpenSCAD 等 CAD 操作序列），而非单纯输出不可编辑的三角网格。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |
| CAD | Computer-Aided Design | 计算机辅助设计，硬件结构建模 |
| DFM | Design for Manufacturing | 面向制造的设计，降低量产成本与风险 |
| LLM | Large Language Model | 大语言模型，常作高层任务/语言接口 |
| STL | Stereolithography (3D model file) | 3D 打印常用的三角网格模型文件格式 |
| URDF | Unified Robot Description Format | 统一机器人描述格式 |
| MJCF | MuJoCo XML Format | MuJoCo 的模型与场景描述格式 |
| SDK | Software Development Kit | 软件开发工具包 |
| AI | Artificial Intelligence | 人工智能 |
| API | Application Programming Interface | 应用程序编程接口 |
| MuJoCo | Multi-Joint dynamics with Contact | 接触丰富的刚体物理仿真引擎 |
| BOM | Bill of Materials | 物料清单，硬件零部件列表 |

## 成熟度与典型用途（2026 前后共识）

整体判断：**已从研究演示进入「可用」阶段，但仍偏早期**。多数产品更适合：

- **快速概念建模**与**机械结构初稿**
- **参数化零件草图**（孔阵列、法兰、支架、简单壳体）
- **3D 打印原型**与实验夹具
- **导出 STEP / STL / DXF** 后在传统 CAD 里二次加工

仍**很难**在无强人工审图的前提下，**完全替代**专业 CAD 工程师完成：**复杂装配**、**全公差链**、**大规模约束与可靠性设计**、**产线级 DFM**。

## 为什么重要

- **硬件与夹具链路**：从概念支架、传感器支架到末端执行器零件，研发流程仍大量依赖 **STEP / 参数化模型** 与供应链沟通；若 LLM 参与设计，需要知道「生成的是否为制造级模型」。
- **与仿真资产的关系**：仿真常用的 **URDF / MJCF** 多消费 **网格与惯性近似**；STEP 往往是**上游真值**或**加工真值**，中间通常还有 **CAD → 网格 / URDF** 的转换与简化（见 [URDF-Studio](../entities/urdf-studio.md) 等工具链）。另一条相邻路线是 **程序化可关节 3D**（例如 [Articraft](../entities/articraft.md) 所归纳的 agent + SDK + harness），侧重带关节与验证闭环的 **仿真就绪网格资产**，与制造向 B-rep 流程目标不同但常在同一仿真管线中汇合。
- **Sim2Real 提示**：仿真里碰撞几何若与加工件不一致，接触与质量属性会漂移；文字生成 CAD 若用于零件原型，仍要做**独立几何校验与测量**（参见 [Sim2Real](./sim2real.md) 中关于模型一致性的讨论）。

## 能力分野（选型心智模型）

| 维度 | 制造向 Text-to-CAD / 脚本 CAD | 常见 Text-to-3D（网格） |
|------|--------------------------------|-------------------------|
| 典型输出 | STEP、带特征或脚本的参数模型 | OBJ、STL、GLB 等 |
| 可编辑性 | 强调尺寸、约束与工程修改 | 多为网格编辑 / 重拓扑 |
| 与 CNC / 公差分析 | 厂商或脚本栈常以此为主叙事 | 通常较弱或非目标 |
| 与游戏 / 渲染 | 可选 | 主战场 |

**说明性机械插图不等于 Text-to-CAD：** [Anatomy](../entities/anatomy-skill.md) 会把技术原理转成可交互的等轴测 SVG/HTML 图，能用机械外观解释运动关系，但它不生成制造级 STEP/B-rep、工程图或机器人仿真模型。它更适合科普与文档表达。

## 核心原理

当代 Text-to-CAD 两条主技术范式分别是：（1）**端到端参数化序列生成**（如 GenCAD / GenCAD-3D / Pointer-CAD v2 通过自回归或对比-扩散潜空间映射生成草图–拉伸等参数指令序列，解决量化精度与规划结构约束）；（2）**LLM/VLM + 执行器反馈脚本合成**（如 Zero-to-CAD 通过多视角渲染监督 Qwen3-VL 生成可执行 CadQuery 代码，或通过 FreeCAD MCP 闭环校验几何合法性）。

## 代表工具谱系（简评）

### Zero-to-CAD（多视角图像→CadQuery）

[Zero-to-CAD](../entities/zero-to-cad.md) 以约 1M 条合成 CAD 构造程序为基础，提供多视角图像到 CadQuery 的 Qwen3-VL-2B 权重与 100K 精选子集。HF 页面将模型和数据集标为 Apache-2.0；发布范围应与论文中的完整代理式数据合成系统区分。

详细链接见 [sources/sites/text-to-cad-tools.md](../../sources/sites/text-to-cad-tools.md)。

### 1. Zoo Design Studio（KittyCAD）

业内公开讨论度较高的 **AI-native 机械 CAD** 路线之一。

- **特点**：自然语言生成 CAD；强调 **可编辑 B-rep / STEP**（而非仅 mesh）；**参数化**与 **Zookeeper** 对话式 CAD Agent；面向机械设计工作流。
- **示例 Prompt（英文，偏行星壳体类零件）**：

```text
Generate a 60mm diameter planetary gearbox housing with four M4 mounting holes.
```

- **适合**：机器人结构件、机械零件、**3D 打印**件、工业设计草模。
- **相对优势**：公开叙事强调「真 CAD 几何体」而非纯三角网格；可与 **KCL** 脚本层互操作（见官方文档）。

### 2. Adam（adamcad.com，口语里常被称作 AdamCAD）

偏 **「在现有 CAD 里干活的 AI 助手」** 而非从零替代整套 CAD。

- **特点**：公开材料强调 **Part editing**、**选区上下文**、**特征树整理**、**参数化串联变量**；提供 **Onshape 扩展**与 **Fusion 扩展**等宿主集成（以应用商店 / 安装页为准）。
- **适合**：机械图纸迭代、在成熟 CAD 会话里用自然语言替代大量细碎点击；对「工程化」预期通常高于纯玩具型 demo。

### 3. Autodesk Fusion 等「AI 增强 CAD」

Autodesk 产品线正在把 **AI** 深度嵌入 **Fusion / Maya / Flow** 等工具链：例如 **生成式设计**、**工程图辅助**、**绘图助手**、部分 **text-to-3D** 能力等。

- **定位**：更贴近 **「AI 增强的专业 CAD」**——在约束求解、图纸、生成式拓扑等环节减负；**不等价于**「一句话端到端生成可投产的全机数字样机」。

### 4. OpenSCAD + LLM（Claude / GPT / Cursor 等）

许多工程师在真实项目里采用的 **脚本化参数 CAD** 路线：

**自然语言 → LLM 生成 OpenSCAD / 类似 DSL → 本地或 CI 中生成几何 → 导出 STL/3MF 等网格**；若下游需要 STEP/B-rep，应进入 [FreeCAD](../entities/freecad.md) 等具备 B-rep 工作流的 CAD 工具转换或重建。

- **优点**：**参数化极强**；**Git / 代码审查**友好；特别适合 **机器人支架、孔位阵列、模块化件**；LLM 对「写程序」往往比对「直接猜 B-rep 拓扑」更稳定。参见 [OpenSCAD 独立工具页](../entities/openscad.md)，注意它的网格导出不等同于可编辑 STEP/B-rep。
- **同类 Python 栈**：[CadQuery](https://cadquery.readthedocs.io/)、[Build123d](https://build123d.readthedocs.io/)（均常见基于 OCCT 的 B-rep 与 STEP 导出，以各自文档为准）。

### 5. CadQuery + AI Agent（学术与开源热点）

大量 **Text-to-CAD** 研究与工程原型共享同一抽象：

**自然语言 → LLM 生成 CadQuery（或类似）Python → 执行后得到 CAD 实体**。

- **原因**：CAD 在实现层往往就是 **程序 + 约束**；LLM 对结构化代码与 API 调用的适配，常优于「一次对话直接闭合复杂 B-rep」。
- **实践提示**：把 **「生成代码」** 与 **「执行与导出」** 拆成可测试步骤（lint、单元几何断言、CI 导出 STEP），比单次黑盒生成更接近工业习惯。

### 6. Agent Skills 全链路（CAD Skills）

[CAD Skills](../entities/cad-skills.md)（[earthtojake/text-to-cad](https://github.com/earthtojake/text-to-cad)）把上述 **LLM + build123d** 抽象 **产品化为可安装 Agent Skills**：

- **CAD skill**：自然语言 brief → **build123d** 源码（`gen_step()`）→ **STEP 真值** → `inspect` / 强制 **snapshot** → **CAD Viewer** handoff；装配用 **AssemblyHelper + 源码级 joints**。
- **机器人描述链**：独立 **URDF / SRDF / SDF** skills，同样以 **`gen_urdf()` 等 Python 源** 为真值、生成时校验。
- **制造延伸**：**step.parts** 标准件检索、**DXF**、**SendCutSend** 上传检查、**G-code 切片** 与 **Bambu Labs** 本地打印（均含 dry-run/谨慎启动叙事）。
- **安装**：`npx skills install earthtojake/text-to-cad`，或 Codex / Claude Code 插件 marketplace；附带 **10 项机械 benchmark**（标定块→行星齿轮级）。

相对 Zoo/Adam 等 **商业 CAD 宿主**，CAD Skills 更偏 **开源 skill 规约 + 本地 CLI 校验**；相对 [Articraft](../entities/articraft.md)，目标仍是 **制造向 B-rep/STEP** 而非仿真就绪可关节网格。

### 6.5 解耦多智能体 + 测试时压缩（MAC）

[MAC](../entities/multi-agent-cad.md)（[Pan-Chera/Multi-Agent-CAD](https://github.com/Pan-Chera/Multi-Agent-CAD)，清华 IEI Lab）把同一条 **LLM + build123d → STEP** 链拆成 **Spec Planner / Geometric Architect / 确定性翻译器 / QA+Aider**，节点之间只传 `CADBrief` / `ArchitectPlan` JSON。它用 CAD Skills 的 **P1–P10** 当单 agent 基线，自报 **116× 更少 token、13× 更低费用、特征通过 99.3%（140/141）**。

- **适合：** 反复修同一件、在乎 API 账单、要落盘审计中间件的机械草稿。
- **不替代 CAD Skills：** 无 URDF / 标准件 / 切片链；Web UI 会在服务端执行生成代码。
- **工程坑：** `pipeline_cache/` 只看文件是否存在，换 prompt 必须清缓存。

### 7. 桌面 CAD + MCP（FreeCAD MCP）

[FreeCAD MCP](../entities/freecad-mcp.md)（[neka-nat/freecad-mcp](https://github.com/neka-nat/freecad-mcp)）走 **「不迁移几何栈、直接遥控已装 FreeCAD」** 路线：

- **Addon + RPC：** FreeCAD 内 **MCP Addon 工作台** 启动 RPC；PyPI **`freecad-mcp`** 向 Claude Desktop 等注册 MCP tools。
- **工具面：** `create_object` / `edit_object` / `execute_code`、`get_view` 截图审图、`insert_part_from_library` 标准件、`run_fem_analysis`（CalculiX）等。
- **适合：** 本机已用 [FreeCAD](../entities/freecad.md) 做支架/夹具/装配，希望用自然语言迭代而保留 **Part Design / Robot 插件** 生态；建模后仍 **导出 STEP** → [step2urdf](../entities/step2urdf.md) 等下游。
- **与 CAD Skills 分工：** 后者偏 **build123d 无头 + skill CLI**；前者偏 **GUI 真值 + MCP**。二者可串联，勿混为同一运行时。

### 8. 学习式 CAD program 生成（GenCAD 家族）

与「LLM 写脚本」并行的一条主线是 **直接学习 CAD 命令序列**（DeepCAD 式 **60×17** 矩阵），再经 **OpenCascade** 编译 B-rep：

| 工作 | 条件模态 | 要点 |
|------|----------|------|
| **[GenCAD](../entities/gencad.md)** | **渲染图** | 对比学习对齐 CAD–图像潜空间 + **潜扩散**；生成 **完整命令历史** 与同库 **检索**（arXiv:2409.16294） |
| **[GenCAD-3D](../entities/gencad-3d.md)** | **点云 / 网格** | 在冻结 CAD 自编码器上对齐 **DGCNN / FeaStNet**；**SynthBal** 缓解复杂度长尾；含真实 **激光扫描** 子集（arXiv:2509.15246） |
| **[Pointer-CAD v2](../entities/paper-pointer-cad-v2.md)** | **文本** | **Plan-Then-Construct** + 指针参数字典；**连续公制尺寸** 与 Vertex/Edge/Face 精度指标（arXiv:2606.29301；代码待发布） |

机器人夹具/结构件若从 **扫描或渲染** 起步，可把 GenCAD 家族视为 **「几何观测 → 可编辑 CAD program」** 的参照实现；若从 **文本尺寸约束** 出发且在乎 **毫米级参数真值**，应同时对照 Pointer-CAD v2。仍须 **人工审图、公差与 DFM** 签核，再进入 STEP→仿真/加工链。

### 9. 面向「3D 资产 / 网格」而非「工业 CAD」的工具

典型取向：**外观、游戏与动画资产、视觉原型**，输出以 **mesh / 纹理** 为主，例如 **Tripo**、**腾讯混元 3D（Hunyuan3D）**、**Meshy**、**Wonder3D** 等路线（见来源索引中的链接）。**遮挡/部分观测** 的保真补全见 NVIDIA SIL [Axolotl3D](../entities/paper-axolotl3d.md)（微调 Hunyuan3D-DiT + 部分点云条件，ECCV 2026）。生成运行时见 [ComfyUI](../entities/comfyui.md)（GPL 节点图引擎）；编排层样本见 [3D Gen Studio](../entities/3dgenstudio.md)：本地 **Kanban/Graph + ComfyUI** 串起文生图→mesh→UV/纹理→GLB/OBJ，并暴露 **MCP** 供代理批处理。相邻但形态不同的一条是 [img2threejs](../entities/img2threejs.md)：单图 → **程序化 Three.js 代码工厂**（Agent Skill + 质量门控），产物可 diff，仍属 **浏览器 WebGL**，不是 STEP/URDF。

- **更适合**：概念造型、渲染、部分粗打印实验；3D Gen Studio 适合 **本地网格生产管线编排**；img2threejs 另适合 **可动画的浏览器 prop / 演示资产**。
- **不适合默认承担**：精密机器人承力结构、**公差与配合设计**、**可制造性闭环**、**大装配约束**——这些仍应回到 B-rep / 专业 CAD 或脚本 CAD 工作流；仿真关节资产另见 [Articraft](../entities/articraft.md)。

## 机器人方向：更推荐的工程路线

对 **腿足 / 人形 / 夹具** 等场景，更值得投入的是：

**LLM + 参数化 CAD（脚本优先）**，而不是赌 **「一句话生成整机复杂装配」**。

更现实的闭环是：

```mermaid
flowchart LR
  NL[自然语言需求] --> LLM[LLM 生成 CadQuery / OpenSCAD / Build123d]
  LLM --> REV[人类调参与几何审阅]
  REV --> EXP[导出 STEP / STL]
  EXP --> PRO[Fusion / SolidWorks 等二次设计]
```

要点：

- **人类在环**：把 LLM 放在「加速草稿与参数探索」的位置，而不是「一次性签发生产图纸」。
- **可验证**：脚本可 diff、可跑测试（体积、孔距、壁厚下限），比单次对话 mesh 更易做回归。
- **与供应链衔接**：STEP 进入企业 CAD 后，再补 **工程图、公差、表面处理与工艺审查**。

## 工程实践

- **机器人选型与管线**：机械支架、传感器转接板等原型部件优先走 **LLM/VLM + CadQuery/OpenSCAD → STEP** 路线，导出后必须经人工尺寸公差审查及物理引擎等效惯量/碰撞网格二次校验，再转入 URDF/MJCF。
- **数据集与开源基准参考**：工程上可用 Zero-to-CAD 100K/1M 合成代码集作为微调或格式参考基准，但在面向产线装配与高强度承力件时仍须依赖专业 CAD 工具完成 FEA 与公差链闭合。
- **2026 年底基准评测与接口启示**：
  - [CADFlow](../entities/paper-cadflow.md)（130 题 FreeCAD/KiCad 工作流）显示前沿模型最高仅 **71.93/100**（GPT-6 Astra），能力从基础几何（80.7%）向装配（59.7%）、导出（55.3%）和制造维护（50.3%）阶梯下降；同一模型（GPT-6.1 Sol）用原生 MCP+Python（68.41）大幅优于纯 CadQuery（51.80）和纯 GUI 键鼠（42.98），提示**选型应将模型能力与原生接口分开验收**。
  - [Parametric CAD Bench v3](../entities/paper-parametric-cad-bench-v3.md)（100 题 FreeCAD 单实体）显示 Opus 5→5.5 总分增量**约 87%** 来自看图重建，但两阶段「建后再改」零分率仍达 41.54%，且不检验特征树复用；企业验收宜用历史变更单（ECN）核对重开文件、约束联动与 BOM 一致性。
  - 行业落地与成本边界线索（如 AdamBench、OpenAI×Mazda、AutoTimeline、Recursive×空研工業、SketchPro 等二手汇总与溯源状态）见[泊松比《2026 全球 AI-CAD 年终盘点！》归档](../../sources/blogs/wechat_poisson_ratio_ai_cad_2026_roundup_2026-12-30.md)。

## 当前能力边界（经验法则）

**现阶段相对容易做好的：**

- 支架、外壳、简单减速器壳体、法兰、**参数化孔位**
- 面向 **3D 打印** 的实验件、简单子装配草图

**仍普遍吃力的：**

- **复杂人形总装**与整机可靠性设计
- **精密公差链**、产线级 **DFM**、大规模 **装配约束** 与维护性设计

## 局限与风险

- **误区**：拿到 STEP 就等于仿真就绪。实际上往往需要**简化拓扑、划分碰撞凸包、对齐坐标系**，再进入 MuJoCo / Isaac 等管线。
- **误区**：把「能生成好看网格」当成「能直接上五轴」。加工可行性仍取决于**材料、公差、夹持与工序**；LLM 输出应视为**初稿**。
- **误区**：忽略合规与数据驻留。涉密或出口管制项目需单独核验供应商的**分区与合同条款**（例如 Zoo 公开站点中的 **ITAR / SOC 2** 叙事仅作线索，不构成法律意见）。
- **误区**：用对话 CAD **替代**设计评审。早期工具更应嵌入 **PR 式审图 + 测量 + 试制** 而不是替代 sign-off。

## 关联页面

- [CADFlow](../entities/paper-cadflow.md) — 跨 5 领域 130 题原生 FreeCAD/KiCad 工作流基准，量化接口差异与长程装配瓶颈。
- [Parametric CAD Bench v3](../entities/paper-parametric-cad-bench-v3.md) — 100 题原生参数化 FreeCAD 基准与 Apache-2.0 确定性验证器。
- [Sculta](../entities/sculta.md)：用声明式脚本生成并验证零件网格；核心不是完整的专业 CAD 工作流。
- [print3d v0.1.0](../entities/print3d.md) — 以 Blender 脚本或现有网格为输入，做打印检查、Bambu Studio 切片与人工复核。

- [NVIDIA USD BRep / SMLib](../entities/nvidia-usd-brep-smlib.md) — 可嵌入的 NURBS B-rep 内核与 OpenUSD/网格互操作实现。

- [URDF-Studio](../entities/urdf-studio.md) — Web 端机器人描述与 BOM 工作流，可与 CAD 出口衔接。
- [Articraft](../entities/articraft.md) — 可关节 3D 资产的 agentic 生成与验证回路（与 STEP/B-rep 主战场相邻、目标侧重仿真交互）。
- [img2threejs](../entities/img2threejs.md) — 图像→程序化 Three.js Agent Skill（浏览器 WebGL 代码资产，非工业 CAD）。
- [ComfyUI](../entities/comfyui.md) — 节点式生成引擎（图像/视频/3D 运行时）；网格外观后端，非 STEP。
- [3D Gen Studio](../entities/3dgenstudio.md) — 本地 ComfyUI 网格生产编排（Kanban/Graph/MCP；GLB/OBJ，非 STEP）。
- [GenCAD](../entities/gencad.md) — 图像条件 **CAD program** 生成与检索（MIT，对比学习 + 潜扩散）。
- [GenCAD-3D](../entities/gencad-3d.md) — 点云/网格条件 **CAD program** 与 **SynthBal** 数据平衡（逆向工程向）。
- [Pointer-CAD v2](../entities/paper-pointer-cad-v2.md) — **Plan-Then-Construct** 命令序列 + 公制参数指针（ECCV 2026）。
- [CAD Skills](../entities/cad-skills.md) — **Agent Skills** 形态的 build123d→STEP→URDF/制造/打印全链路参考实现。
- [CAD 1000 Hours](../entities/cad-1000-hours-dataset.md) — Markov AI **桌面 CAD 录屏 + 键鼠 + 工程交付物** 大规模 computer-use 语料（HF）。
- [Multi-Agent CAD（MAC）](../entities/multi-agent-cad.md) — 四段 LangGraph + 确定性翻译器；同一套 Skills 基准上压测试时 token。
- [FreeCAD MCP](../entities/freecad-mcp.md) — **MCP + 桌面 FreeCAD RPC** 的自然语言建模与 FEM 桥接。
- [Atom01 Hardware](../entities/atom01-hardware.md) — 开源硬件仓中 **CAD / BOM** 与仿真描述分层的实例。
- [Sim2Real](./sim2real.md) — 几何与动力学一致性问题。

## 推荐继续阅读

- [Zoo Text-to-CAD 教程](https://zoo.dev/docs/developer-tools/tutorials/text-to-cad)
- [Zoo ML API 文档](https://zoo.dev/docs/developer-tools/api/ml?lang=python)
- [KCL 语言文档](https://docs.zoo.dev/docs/kcl)
- [CadQuery 文档](https://cadquery.readthedocs.io/) · [Build123d 文档](https://build123d.readthedocs.io/)
- [OpenSCAD](https://openscad.org/)
- [Autodesk 生成式设计（Generative Design）](https://www.autodesk.com/solutions/generative-design)（理解「AI 增强」与「全自动整机 CAD」的差别）

## 参考来源

- [文字生成 CAD / 对话式 CAD 工具（原始资料索引）](../../sources/sites/text-to-cad-tools.md)
- [GenCAD 论文摘录（arXiv:2409.16294）](../../sources/papers/gencad_arxiv_2409_16294.md)
- [GenCAD-3D 论文摘录（arXiv:2509.15246）](../../sources/papers/gencad3d_arxiv_2509_15246.md)
- [Pointer-CAD v2 论文摘录（arXiv:2606.29301）](../../sources/papers/pointer_cad_v2_arxiv_2606_29301.md)
- [CAD Skills 仓库源归档（earthtojake/text-to-cad）](../../sources/repos/earthtojake-text-to-cad.md)
- [MAC 仓库源归档（Pan-Chera/Multi-Agent-CAD）](../../sources/repos/multi-agent-cad.md)
- [img2threejs 仓库源归档](../../sources/repos/img2threejs.md)
- [freecad-mcp 仓库源归档](../../sources/repos/freecad-mcp.md)
- [3D Gen Studio 官网 / 仓库归档](../../sources/sites/3dgenstudio-com.md) · [sources/repos/3dgenstudio.md](../../sources/repos/3dgenstudio.md)
- [泊松比《2026 全球 AI-CAD 年终盘点！》（二手综述与一手溯源表）](../../sources/blogs/wechat_poisson_ratio_ai_cad_2026_roundup_2026-12-30.md)
