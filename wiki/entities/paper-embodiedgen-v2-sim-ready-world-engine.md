---
type: entity
tags:
  - paper
  - world-models
  - simulation
  - 3d-generation
  - embodied-ai
  - horizon-robotics
  - infinigence
  - open-source
  - china-embodied-opensource
status: complete
updated: 2026-12-07
arxiv: "2607.07459"
project: https://horizonrobotics.github.io/EmbodiedGen/
code: https://github.com/HorizonRobotics/EmbodiedGen
related:
  - ../overview/wm-action-consequence-category-03-geometry-4d.md
  - ../concepts/world-action-models.md
  - ../methods/generative-world-models.md
  - ../methods/vla.md
  - ../overview/robot-world-models-action-consequence-technology-map.md
  - ../entities/paper-gigaworld-1-policy-evaluation.md
  - ../entities/wwsimbench.md
  - ../entities/paper-deform360-deformable-visuotactile-dataset.md
  - ../overview/china-domestic-embodied-opensource-76-companies-technology-map.md
  - ../queries/china-domestic-opensource-424-coverage.md
sources:
  - ../../sources/papers/embodiedgen_v2_arxiv_2607_07459.md
  - ../../sources/repos/embodiedgen.md
  - ../../sources/datasets/embodiedgen-data.md
  - ../../sources/blogs/wechat_embodied_ai_lab_robot_world_models_action_consequence_2026.md
  - ../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md
  - ../../sources/repos/cn_os_embodiedgen_v2.md
original:
  - ../../sources/papers/embodiedgen_v2_arxiv_2607_07459.md
summary: "EmbodiedGen V2（arXiv:2607.07459）：开源 sim-ready 3D 世界引擎；统一表征生成带碰撞/物理/affordance/模拟器接口的任务世界；83.3% 免改可用；RL 仿真 9.7%→79.8%、真机 21.7%→75.0%；配套 EmbodiedGenData（~4.1K 资产 / 346 GB）。"
---

# EmbodiedGen V2（Simulation-Ready 3D World Engine · arXiv:2607.07459）

**EmbodiedGen V2**（*EmbodiedGen V2: An Agentic, Simulation-Ready 3D World Engine for Embodied AI*，[arXiv:2607.07459v3](https://arxiv.org/abs/2607.07459)，地平线 Horizon Robotics + 无问芯穹 WuwenAI，[项目页](https://horizonrobotics.github.io/EmbodiedGen/)）从 **可看 3D 场景** 推进到 **可执行 sim-ready 环境**：统一双层表征耦合 **metric 几何、物理有效性、部件交互可供性、任务语义与跨模拟器接口**（URDF / MJCF / USD），支持 **操纵 / 导航 / 移动操作** 的 **在线 RL 与 sim-to-real**。

## 一句话定义

**世界模型补「环境层」：从自然语言任务或图像生成带凸碰撞体、物理属性、部件可供性与跨模拟器接口的可执行三维世界，直连策略训练与评测闭环。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RL | Reinforcement Learning | 生成环境上 **在线强化学习** 微调 VLA 策略 |
| VLA | Vision-Language-Action | 下游闭环验证中以生成环境微调的视觉–语言–动作策略 |
| WM | World Model | 本文偏 **可执行 3D 环境生成引擎** 而非单帧视频预测 WM |
| CoACD | Approximate Convex Decomposition for 3D Meshes | 3D 网格近似凸分解算法，为刚体物理引擎提供稳定碰撞代理 |
| URDF | Unified Robot Description Format | 本文跨引擎打包的统一中间资产格式（SAPIEN / Isaac Gym / PyBullet） |
| MJCF | MuJoCo XML Format | 自动转换目标格式之一（MuJoCo / Genesis） |
| USD | Universal Scene Description | 自动转换目标格式之一（Isaac Sim / Omniverse 管线） |
| Scene Graph | — | 有向单父节点树，编码角色与 `ON / INSIDE / FLOOR / IN` 空间关系 |
| Vibe Coding | — | 基于 Agent–Skill–Harness 的 **有状态 NL 对话式** 3D 世界编辑 |

## 为什么重要

- **补齐策展三层之「环境层」：** [RynnWorld-4D](./paper-rynnworld-4d-rgb-depth-flow.md) / [MECo-WAM](./paper-meco-wam-4d-geometry-cotraining.md) 偏 **像素–几何预测**；EmbodiedGen V2 提供 **可碰撞、可交互、可 RL 的完整场景**。
- **83.3% 任务驱动世界免人工修改即可下游仿真：** 降低 **digital twin 手工成本**——与 [GigaWorld-1](./paper-gigaworld-1-policy-evaluation.md)「减真机评测」形成 **数据–环境–评估** 三角。
- **在线 RL + sim-to-real 实证：** 纯生成环境在线 RL 仿真 SR **9.7% → 79.8%**；迁移真机 **21.7% → 75.0%**（12 场景 240 trials），非仅 **视觉质量** 指标。
- **V1 → V2 架构跃迁：** 引入多房间拓扑 $S=(R,F,C)$、**实例级可寻址可编辑** 家具、**可变形体**（布料/软体）部署与 **Vibe Coding** 有状态编辑，克服 V1 全景单 mesh **相机平移受限** 与单次重生成痛点。

## 核心原理

EmbodiedGen V2 定义了 **sim-ready 输出契约**（度量几何 + 物理有效资产 + 任务语义/可供性 + 标准仿真接口），并通过 **对象–场景双层统一表征**（§2.1）由五大模块渐进构造：

| 模块（论文章节） | 核心机制与关键设计 |
|------------------|---------------------|
| **Sim-Ready 资产管线（§2.2）** | 五阶段流程：输入准备（SD3.5/Kolors 文生图；Rembg/SAM/RMBG 前景分割；遮挡单图用 **3D-Fixer** 以可见点云为锚点条件化冻结 TRELLIS 在位补全）→ 可插拔 3D 生成（**TRELLIS / SAM3D / Hunyuan3D**，产出 3DGS + mesh）→ 拓扑修复简化 + **CoACD** 凸分解（失败回退原 mesh）+ UV 展开与可微光栅化纹理烘焙 → VLM 多视图恢复真实尺度/质量/摩擦并统一缩放 → **URDF** 中间打包与 **MJCF / USD** 自动导出（并支持布料可变形网格导出至 Genesis）。全流程嵌入 **三级质量门控**（前景语义/分割完整性、多视图几何完整性自动换 seed 重试、LAION 美学评分过滤）。 |
| **Affordance 自动标注（§2.3）** | 三阶段：① **P3-SAM** 采样点云分割并投影回面片，经几何平滑合并 + 去碎片后处理与 VLM 多视图合并校验（平均部件数 5.3 → 3.6）；② 固定调色板 2×3 RGB/mask 对齐渲染送 **GPT-5.4** 输出 `part name / graspability / grasp scenarios / functional labels / semantic description` 并由 VLM checker 修订；③ **GraspGen** 生成 6-DoF 候选抓取并在 **SAPIEN** 执行闭合–抬起–扰动–放下检验，剔除滑移 > 5 cm 或 > 30° 的候选。 |
| **任务驱动交互世界（§2.4）** | “绿幕式”背景与最小交互前景因子分解：LLM 先分解五语义角色（`ROBOT / BACKGROUND / CONTEXT / TARGETS / DISTRACTORS`）并约束刚体与常识一致性 → 二次 LLM 构建浅层单父节点 Scene Graph（`ON / INSIDE / FLOOR / IN`）→ 线上生成或离线资产库检索 → 按 **BFS**（兄弟按投影面积降序）采样位姿，满足支撑谓词 $\text{Support}(B_c(p_c), H_p)=1$、碰撞 $\text{IoU}=0$ 及机器人前向可达域约束 → SAPIEN 重力沉降消除残余穿插/悬空，导出标准化 `layout.json`。 |
| **大规模多房间场景（§2.5）** | 输出三元组 $S = (R, F, C)$（含门窗连通的房间拓扑 $R$、逐房间可独立寻址家具实例 $F$、全局房屋坐标系 $C$）：① VLM 任务路由决定房间作用域与四档复杂度 $\ell \in \{\text{Minimalist, Simple, Medium, Detail}\}$；② 改造 Infinigen 程序化生成器为 **仿真导向分层求解器**（骨架大件 → 支撑面中尺度物 → 桌面杂物，抑制不可解析装饰几何并按连通/门洞通行性重采样）；③ 逐实例拆分、批量 CoACD 凸分解、质心归零规范化并导出 URDF/USD，无缝挂载为任务场景 `Background` 节点。 |
| **有状态 Vibe Coding（§2.6）** | Agent–Skill–Harness 架构维持演化状态 $S_t = (G_t, A_t, P_t, H_t)$（Scene Graph、sim-ready 资产、6-DoF 位姿、对话与技能调用历史）。通过 4 类抽象 9 项技能（Asset grounding、World composition、`spatial-computing` 分房 2D 平面图画布编辑、`sim-runner` 仿真验证）执行 **Parse–Ground–Invoke–Commit**（Algorithm 1），失败返回结构化诊断且不污染 $S_t$；参考适配器兼容 OpenAI Codex、Gemini CLI 与 Claude Code 插件。 |

### 流程总览

```mermaid
flowchart TB
  NL[自然语言任务或图像]
  SG[Scene Graph 解析与任务路由]
  ASSET[可插拔 3D 资产与大场景求解\nTRELLIS / SAM3D / Hunyuan3D / Infinigen]
  POST[三级质检 · 修复 · CoACD · 物理恢复 · Affordance]
  WORLD[BFS 布局 + SAPIEN 重力沉降]
  EXPORT[URDF 中间层 → MJCF / USD]
  SIM[SAPIEN · MuJoCo · Genesis · Isaac · PyBullet]
  RL[在线 RL / VLA 训练]
  REAL[Sim-to-real 真机]
  NL --> SG --> ASSET --> POST --> WORLD --> EXPORT --> SIM
  SIM --> RL --> REAL
  VIBE[Vibe Coding 有状态技能编辑 St] --> WORLD
```

## 实验与评测

### 1) Sim-Ready 资产管线消融（Table 2，200 held-out assets，SAM3D + 单 RTX 4090）

| 配置 | 人工接受率 ↑ | 碰撞抓取成功率 ↑ | 单资产耗时 (min) ↓ | 视觉 Mesh (MB) ↓ | 碰撞 Mesh (MB) ↓ |
|------|------------|----------------|-------------------|-----------------|-----------------|
| **Full pipeline** | **96.5%** | **98.6%** | 2.6 ± 0.4 | **1.43 ± 0.63** | **0.29 ± 0.21** |
| w/o Quality checker | 91.0%（-5.5 pt） | 98.1% | **2.2 ± 0.4** | 1.44 ± 0.63 | 0.30 ± 0.22 |
| w/o Mesh fixing | 95.5% | 98.3% | 21.3 ± 22.8（~8× 慢） | 51.63 ± 25.87 | 0.31 ± 0.26 |
| w/o Convex decomp. | 94.5% | 96.5% | 2.3 ± 0.3 | 1.45 ± 0.64 | 1.45 ± 0.64 |

### 2) Affordance 自动标注级联消融（Table 3，200 assets，GPT-5.4 + SAPIEN，滑移阈值 5 cm / 30°）

| 配置 | 分割通过率 ↑ | 语义有效率 ↑ | 抓取覆盖率 ↑ | 端到端通过率 ↑ | 单资产耗时 (s) ↓ |
|------|------------|------------|------------|--------------|----------------|
| Baseline（原始 P3-SAM） | 47.0% | 98.9% | 66.7% | 31.0% | 109 ± 45 |
| + 几何后处理 | 56.5% | 97.3% | **74.6%** | 41.0% | 105 ± 41 |
| **+ 后处理 + VLM 合并** | **69.5%** | **99.3%** | 72.5% | **50.0%（+19.0 pp）** | **94 ± 30** |

> VLM 校验将平均部件数从 5.3 压降至 3.6，使下游语义标注与抓取仿真总开销反降，整体反而更快。

### 3) 任务驱动交互世界评测（Table 4，150 多样化 NL 任务，单 RTX 4090 全在线顺序生成）

| 维度 | 指标 | 论文实测值 |
|------|------|-----------|
| 任务到场景图 | 生成世界数 / 资产实例 / 类别 | **150** worlds / **778** 实例（均值 **5.19**/world）/ **128** 类 |
| 资产实例化耗时 | 背景资产 / 单物体资产 / 单世界总耗时 | **25.5 ± 3.5 min** / **3.6 ± 1.1 min** / **47.7 ± 5.4 min** |
| 单次 QA 通过率 | 语义外观 / 网格几何 / 跨模态文本–3D 对齐 | **76.2%** / **75.9%** / **91.0%**（平均 **1.35** 次重试/有效资产） |
| 世界级验收 | 人工检验免改直接可用率 | **83.3%** |

### 4) 下游闭环策略验证（§3.4 & Table 5，汇总 Choi et al. [6] `arXiv:2603.18532` 与 [7] `arXiv:2605.11151`）

| 验证维度 | 实验设置 | 论文报道结果 |
|----------|----------|-------------|
| **纯生成环境在线 RL** | 仅用 EmbodiedGen 生成场景微调 BridgeV2 预训练 $\pi_0$（$\pi_{\text{pre}}$） | 仿真 SR **9.7% → 79.8%**；平均完成时间 **10 s → 8 s** |
| **场景分布扩展性** | 训练生成场景数从 $N=1$ 扩至 $N=50$ | OOD SR **53.2% → 77.9%**；ID–OOD 差距 **41.1 → 2.6 pp** |
| **手工场景泛化对比** | 在 3 个手工 SimplerEnv 场景训练并跨测 EmbodiedGen | 手工场景 **96.7%**，迁移 EmbodiedGen 仅 **36.0%** |
| **真机迁移** | 12 真实场景、240 次真机试验（加域随机化） | 真机 SR **21.7% → 75.0%**；动力学失败率 **66.7% → 18.3%** |
| **离线到在线 RL 扩展** | RankQ [7] 叠方块任务（144 次真机试验） | 真机 SR **43.1% → 88.9%** |

## 源码运行时序图

入口命令：`layout-cli --task_descs "Put the cup on the wooden tray on the desk" --bg_list outputs/example_gen_scenes/scene_part_list.txt --output_root outputs/layouts_gen --insert_robot`（即 `embodied_gen.scripts.gen_layout:entrypoint`），随后可用 `sim-cli --layout_path .../layout.json` 单独重放。

```mermaid
sequenceDiagram
    autonumber
    participant U as 用户 layout-cli
    participant GL as gen_layout.py
    participant LY as models/layout.py
    participant T3 as textto3d.py
    participant I3 as imageto3d.py
    participant UG as URDFGenerator
    participant GE as utils/geometry.py
    participant SS as simulate_sapien.py
    U->>GL: tyro 解析 LayoutGenConfig 并进入 entrypoint
    GL->>LY: build_scene_layout 调 GPT 拆解任务并生成 scene_tree.jpg
    LY-->>GL: 返回 LayoutInfo 含场景树与各物体描述
    loop 每个非背景物体
        GL->>T3: text_to_3d 传入物体描述
        T3->>T3: text_to_image 生成候选图并过 SEMANTIC_CHECKER 与 SEG_CHECKER
        T3->>I3: imageto3d_api 分割后调 image3d_model_infer 得 3DGS 与 mesh
        I3->>UG: URDFGenerator 生成 URDF 并做凸分解与物理属性估计
        I3-->>T3: 质检后写入 result 目录
        T3-->>GL: 返回 generation_log 含 assets 与 quality
    end
    GL->>GL: SemanticMatcher 从 bg_list 检索背景场景并复制到 background
    GL->>GE: bfs_placement 按场景树做 BFS 摆放并写 layout.json
    GL->>SS: sim_cli 传入 layout_path 与 insert_robot
    SS->>SS: SapienSceneManager 加载资产与 Franka 机器人并 scene.step
    SS-->>U: FrankaPandaGrasper 计算抓取动作并渲染 Iscene.mp4
```

图依据：`HorizonRobotics/EmbodiedGen@f012419`（2026-12-07 核对），通读了 `pyproject.toml` 的 `[project.scripts]`、README 运行步骤、`embodied_gen/scripts/gen_layout.py`、`imageto3d.py`、`simulate_sapien.py`、`textto3d.py` 关键段、`models/layout.py` 的 `build_scene_layout` 及 `utils/inference.py` 的 `image3d_model_infer`；未下载权重、未配置 GPT 后端、未实际运行，`URDFGenerator` 内部与 `text_to_image` 所用扩散模型仅按调用点标注，未展开。

## 工程实践

| 入口 | 用途 |
|------|------|
| **安装** | `git clone` → `git checkout v2.0.0` → `conda`（Python 3.10.13）+ `bash install.sh basic`（可选 `cu126` / `affordance` / `room` / `scene3d` profile）；亦提供 Docker `wangxinjie/embodiedgen` |
| **`img3d-cli` / `text3d-cli`** | 图/文 → sim-ready URDF + mesh + 3DGS；`--image3d_model` 切换 SAM3D / TRELLIS / Hunyuan3D |
| **`texture-cli`** | 已有 mesh 重纹理（支持中英文 prompt） |
| **`affordance-cli`** | 部件级 affordance + SAPIEN 仿真验证 6-DoF 抓取 |
| **`room-cli` / `scene3d-cli`** | 多房间可编辑房屋；3DGS 背景场景 |
| **`layout-cli` + `sim-cli`** | NL 任务 → `layout.json` → SAPIEN 渲染/仿真 |
| **Vibe Coding 插件** | 论文适配器支持 OpenAI Codex 与 Gemini CLI；仓库提供 Claude Code `/embodiedgen:*`（`gen_assets` / `gen_layout` / `vibe3d` 等） |
| **`parallel_sim.py`** | 从 layout 启动并行 `gym` 环境做在线 RL |
| **`eval_collision_success.py`** | ManiSkill + SAPIEN 抓取/碰撞成功率评测 |

- **跨模拟器导出：** 生成 URDF 可直接用于 SAPIEN / Isaac Gym / PyBullet；经 `MeshtoMJCFConverter` / `MeshtoUSDConverter` 转为 MuJoCo / Genesis / Isaac Sim，RoboVerse 提供了标准资产与布局的在线加载示例（Fig. 6 验证六引擎对齐）。
- **算力与复用建议：** 单张 RTX 4090 全在线生成单个任务世界平均耗时 **47.7 ± 5.4 min**（背景占 25.5 min），大规模 RL 训练应优先检索离线资产库 [EmbodiedGenData](https://huggingface.co/datasets/HorizonRobotics/EmbodiedGenData)（`dataset_index.csv` 索引约 **4.1K** 条资产，~346 GB，Apache-2.0，支持 [Gallery Explorer](https://huggingface.co/spaces/HorizonRobotics/EmbodiedGen-Gallery-Explorer) 浏览），把在线生成留给长尾定制对象。多数管线需自备 `embodied_gen/utils/gpt_config.yaml`。
- **在线 demo（HF Spaces）：** Image-to-3D、Text-to-3D、Texture-Gen 等，索引见[文档 Services](https://horizonrobotics.github.io/EmbodiedGen/docs/)。

## 结论

**EmbodiedGen V2 补的是世界模型缺的「环境层」：核心判据不是静态视觉好不好看，而是生成出来的三维世界能否以可控成本直接用于碰撞仿真、在线 RL 与 sim-to-real。**

1. **闭环可执行性已获实证，而非只刷视觉指标：** 资产接受率 96.5%、碰撞成功 98.6%、任务世界免改可用 83.3%，下游基于纯生成环境的在线 RL 将仿真成功率从 9.7% 推至 79.8%、真机从 21.7% 推至 75.0%，且生成场景从 $N=1$ 扩至 $N=50$ 将 ID–OOD 差距压到 2.6 pp。
2. **网格修复与凸分解是工程性价最高的环节：** 去掉 Mesh fixing 会让单资产耗时暴涨 8×（2.6 → 21.3 min）、体积膨胀 36×（1.43 → 51.63 MB），批量加载直接不可行；CoACD 凸分解以几乎零额外耗时换取稳定的接触抓取。
3. **Affordance 自动标注仍处于半可用产率：** 即使加入几何后处理与 VLM 合并校验，200 资产端到端 Affordance 通过率仅 50.0%（分割通过率 69.5%、抓取覆盖率 72.5%），上游直接用作全自动接触规划需保留过滤阈值。
4. **在线生成耗时决定生产用法必须是“离线库复用 + 增量微调”：** 全在线单世界耗时 47.7 min（背景占半数以上），结合 4.1K+ EmbodiedGenData 资产库和 Vibe Coding 局部增量编辑才是可行的规模化工作流。
5. **与视频世界模型分工正交：** [GigaWorld-1](./paper-gigaworld-1-policy-evaluation.md) 类视频 WM 预测未来观测并做策略代理评估，EmbodiedGen V2 提供可交互 3D 物理状态供 RL 探索与跨引擎部署，二者互补而非替代。

## 与其他工作对比

| 工作 | 关系 |
|------|------|
| **[GigaWorld-1](./paper-gigaworld-1-policy-evaluation.md)** | **视频 WM 策略评估**；EmbodiedGen V2 提供 **3D 可执行环境** |
| **EmbodiedGen V1** | 内容工具包（全景单 mesh 背景）→ V2 **世界引擎 + 多房间拓扑 + Vibe Coding** |
| **经典 sim digital twin** | 人工建模成本高、SimplerEnv 跨分布仅 36.0%；EmbodiedGen **生成 + 物理验证 + 场景缩放** |
| **[Deform360](./paper-deform360-deformable-visuotactile-dataset.md)** | **真实视触觉可变形数据**；EmbodiedGen **合成可变形 sim 资产（Genesis）** |
| **2D video WM（Cosmos 等）** | 预测 **未来像素画面**；EmbodiedGen 产出 **可碰撞、可 RL 的 3D 状态** |

## 常见误区或局限

- **误区：** 等同于 **纯 mesh 生成**；关键是 **sim-ready 契约**（凸碰撞体、质量/摩擦/尺度、affordance、跨引擎 API）。
- **误区：** 83.3% 免改可用表示 **任意 NL 都零失误**；剩余 16.7% 失败集中于 **Scene Graph 关系错误**（如柠檬初始生成在碗内）、**物体尺度与夹爪不匹配**（海绵过大）、**边缘放置物理不稳定**（水桶靠近桌沿滚落）（Fig. 11）。
- **资产与标注局限：** Text-to-3D 仍会出现多物体粘连、局部结构缺损（如缺桌腿）或多余部件（Table 4 单次质检通过率 75.9%–91.0%）；Affordance 端到端通过率 50.0% 说明部件分割与可行抓取覆盖仍有明显损耗。
- **效率与系统局限：** 全在线生成单世界需 **47.7 ± 5.4 min**（单 RTX 4090），依赖外部 VLM（如 GPT-5.4）与 `gpt_config.yaml` 配置；任务分解聚焦刚体操作，生成分布与真机视觉/接触丰富动力学之间仍有 gap，跨模拟器数值参数需额外校准。

## 关联页面

- [wm-action-consequence-category-03-geometry-4d](../overview/wm-action-consequence-category-03-geometry-4d.md) — 环境层支柱
- [wm-action-consequence-category-04-eval-posttrain](../overview/wm-action-consequence-category-04-eval-posttrain.md) — 环境扩展与评测成本
- [动作后果技术地图](../overview/robot-world-models-action-consequence-technology-map.md) — 三层信息索引
- [GigaWorld-1](./paper-gigaworld-1-policy-evaluation.md) — WM 评估基础设施
- [Generative World Models](../methods/generative-world-models.md) — 生成式世界建模总语境
- [强化学习](../methods/reinforcement-learning.md) — 奖励驱动策略优化与在线 RL 训练方法
- [World-Action Models](../concepts/world-action-models.md) — 世界模型与动作策略联合建模概念

## 参考来源

- [EmbodiedGen V2 论文全文归档（arXiv:2607.07459v3）](../../sources/papers/embodiedgen_v2_arxiv_2607_07459.md)
- [EmbodiedGen 官方仓库](../../sources/repos/embodiedgen.md)
- [EmbodiedGenData 数据集](../../sources/datasets/embodiedgen-data.md)
- [具身智能研究室 · 世界模型动作后果专题导读（2026-07）](../../sources/blogs/wechat_embodied_ai_lab_robot_world_models_action_consequence_2026.md)
- [EmbodiedGen V2 源码归档](../../sources/repos/cn_os_embodiedgen_v2.md)（<https://github.com/HorizonRobotics/EmbodiedGen>）
- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)

## 推荐继续阅读

- [EmbodiedGen V2 论文（arXiv:2607.07459）](https://arxiv.org/abs/2607.07459)
- [EmbodiedGen 项目页](https://horizonrobotics.github.io/EmbodiedGen/)
- [EmbodiedGen 文档](https://horizonrobotics.github.io/EmbodiedGen/docs/)
- [GitHub 仓库](https://github.com/HorizonRobotics/EmbodiedGen)
- [EmbodiedGenData 数据集](https://huggingface.co/datasets/HorizonRobotics/EmbodiedGenData)
- [GigaWorld-1 论文实体](./paper-gigaworld-1-policy-evaluation.md)
- [WWSimBench（无问 WWBench 仿真资产 HF v0.1）](./wwsimbench.md)

## Awesome Agentic Robots 导航补充

- **论文入口：** [arXiv:2607.07459](https://arxiv.org/abs/2607.07459)。
- **项目或官方发布入口：** [项目页](http://horizonrobotics.github.io/EmbodiedGen)。
- **清单记录：** `survey_ax_2607_07459`；本次仅补充身份与链接，未重新通读或核验已有结论。
