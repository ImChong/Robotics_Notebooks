---
type: entity
tags: [generative-ai, simulation, articulated-bodies, dataset, llm-agents, 3d-assets]
status: complete
original: ../../sources/sites/articraft3d-github-io.md
date: 2026-05-16
updated: 2026-12-12
related:
  - ./paper-from-parts-to-sim.md
  - ../concepts/text-to-cad.md
  - ../concepts/sim2real.md
  - ./paper-physforge-physics-grounded-3d-assets.md
  - ./artisan.md
  - ./physx-omni.md
  - ./urdf-studio.md
  - ./cad-skills.md
  - ./img2threejs.md
  - ./3dgenstudio.md
  - ./comfyui.md
  - ./mujoco.md
  - ./paper-agentic-real2sim.md
  - ./paper-agenticstar.md
  - ./paper-video2door-traversal.md
  - ./paper-diffgi.md
  - ./litereality-agent.md
sources:
  - ../../sources/sites/articraft3d-github-io.md
  - ../../sources/repos/mattzh72-articraft.md
  - ../../sources/papers/physx_omni_arxiv_2605_21572.md
  - ../../sources/repos/3dgenstudio.md
summary: "Articraft 将「可关节 3D 资产生成」表述为受限工作区内的程序化 agent 回路：LLM 在 SDK 上编写/修改生成程序，执行 harness 返回编译与验证类结构化反馈并迭代，目标为带关节限位与 PBR 的仿真就绪对象；配套 Articraft-10K 数据集与公开代码仓。"
---

# Articraft

## 一句话定义

**Articraft** 是一套面向 **可扩展可关节 3D 资产生成** 的 **agentic** 管线：在**受限工作区**（如单一可写 `model.py`、只读 SDK 文档与小动作空间）中，由 **LLM 驱动编码代理**调用 **面向 LLM 的 SDK** 描述部件、几何组合、**关节与运动限位**及**验证测试**；**执行 harness** 编译或对中间资产做探测，把 **结构化反馈** 回传给代理以迭代，直至得到项目页所宣称的 **simulation-ready**、带 **PBR** 的可交互对象。论文预印本为 **arXiv:2605.15187**；实现与资源见 [GitHub](https://github.com/mattzh72/articraft)，概览与 Demo 见 [项目主页](https://articraft3d.github.io/)。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |
| LLM | Large Language Model | 大语言模型，常作高层任务/语言接口 |
| SDK | Software Development Kit | 软件开发工具包 |
| CAD | Computer-Aided Design | 计算机辅助设计，硬件结构建模 |
| URDF | Unified Robot Description Format | 统一机器人描述格式 |
| MJCF | MuJoCo XML Format | MuJoCo 的模型与场景描述格式 |
| MuJoCo | Multi-Joint dynamics with Contact | 接触丰富的刚体物理仿真引擎 |
| VLM | Vision-Language Model | 视觉-语言多模态理解模型，VLA 的上游 |

## 为什么重要

- **资产瓶颈**：机器人仿真与图形管线长期需要 **带关节与物理语义** 的大量对象；纯「静态网格」往往缺少一致关节与限位信息，Articraft 把问题表述为 **可执行程序 + 验证闭环**，与一次性黑盒生成形成对照。
- **与 CAD / URDF 工位的相邻性**：输出强调 **仿真就绪** 与 **程序化定义**，可与 [文字生成 CAD](../concepts/text-to-cad.md)（B-rep / STEP 取向）、[URDF-Studio](./urdf-studio.md)（机器人描述编辑）在 **「描述 → 可执行资产」** 谱系上对照阅读。
- **数据侧**：公开 **Articraft-10K**（万余级可关节资产）叙事，可作为 **操作与场景仿真** 数据扩充路线的参照样本（许可与字段定义以论文与仓库为准）。

## 核心结构（据项目页与论文条目归纳）

| 模块 | 角色 |
|------|------|
| **受限工作区** | 控制可写文件与动作空间，降低代理漂移；提供精选示例与只读 SDK 文档。 |
| **LLM 友好 SDK** | 供程序定义几何部件、装配、关节/限位与测试，而非直接操作三角网格顶点。 |
| **执行 harness** | 运行生成程序、编译或探测当前资产，返回 **验证信号** 与结构化诊断。 |
| **迭代回路** | 失败驱动修订 `model.py` 类入口，直至满足测试与资源完整性约束。 |

## 流程总览

```mermaid
flowchart TB
  A["物体自然语言描述 / 任务约束"] --> B["受限工作区：只读 SDK + 示例"]
  B --> C["LLM 编辑可写程序\n(model.py 等)"]
  C --> D["执行 harness：\n编译 / 探测 / 跑验证测试"]
  D --> E{通过?}
  E -->|否| F["结构化反馈\n(几何/关节/测试失败)"]
  F --> C
  E -->|是| G["仿真就绪可关节资产\n(+ PBR 等)"]
```

## 工程实践

- **受限工作区防漂移**：仅开放 `model.py` 可写与只读 SDK 文档，配合 `--max-cost-usd` 预算上限控制 LLM 迭代成本。
- **验证闭环前置**：将关节限位、碰撞体与导出格式检查写入 harness 验证测试，避免仅凭渲染外观判定「仿真就绪」。

## 常见误区或局限

- **误区**：把「能生成好看静态模型」等同于 **关节与接触在仿真中开箱可用**。实际仍依赖 **限位、惯性字段、碰撞体与坐标系** 是否与目标引擎一致（参见 [Sim2Real](../concepts/sim2real.md) 中模型一致性讨论）。
- **误区**：忽略 **许可与再分发**：Articraft-10K 与代码的商用边界须以 **仓库 LICENSE 与数据卡** 为准，不宜仅凭项目页截图推断。
- **局限**：公开材料强调 **agent + SDK + harness** 形态；与具体 **URDF/MJCF/USD** 导出字段的对应关系需在论文与代码中逐项核对。

## 源码运行时序图

入口：`uv run articraft generate "<prompt>"`（`[project.scripts]` 中 `articraft = cli.main:main`；`--max-cost-usd`、`--model` 等覆盖 `.env` 默认值）。

```mermaid
sequenceDiagram
  autonumber
  participant U as 使用者
  participant CLI as cli/main.py（_run_generate）
  participant R as agent/runner.py（main）
  participant S as agent/single_run.py
  participant H as agent/harness.py（ArticraftAgent）
  participant P as agent/providers（LLM 适配层）
  participant T as agent/tools（ToolRegistry）
  participant C as agent/compiler.py（compile_urdf_report）
  U->>CLI: articraft generate "<prompt>"
  CLI->>CLI: 解析模型、provider、thinking level（缺省读 .env）
  CLI->>R: agent_runner.main(argv)
  R->>S: run_from_input_impl：StorageRepo.ensure_layout，建 RecordStore、RunStore
  S->>S: execute_single_run：_build_single_run_context，建 staging 目录
  S->>H: ArticraftAgent(...)，agent.run(user_content)
  loop 每一轮，直到 max_turns
    H->>P: llm.generate_with_tools(messages, tools=ToolRegistry 的 schemas)
    P-->>H: 文本与 tool_calls
    alt 调用 compile_model
      H->>C: _execute_compile_model → compile_urdf_report_maybe_timeout（默认超时 300 秒）
      C->>C: _compile_worker：load_model_globals 用 runpy 执行 model.py，导出 URDF
      C-->>H: CompileReport（URDF XML、QC 警告、compile_signals）
    else 其他工具（读写代码、probe_model、find_examples 等）
      H->>T: build_invocation(name, args) 后执行
      T-->>H: ToolResult
    end
  end
  alt 编译与 QC 通过
    S->>S: write_success_record 落盘记录
  else 失败或超出上限
    S->>S: _persist_failure 写运行结果
  end
  S-->>U: 输出记录 ID 或失败信息
```

图依据：articraft@959f145，读过 `cli/main.py`（`_run_generate`、解析器与 `generate` 子命令）、`agent/single_run.py`（`run_from_input_impl`、`execute_single_run` 主流程段）、`agent/harness.py`（`run` 循环与工具分发段）、`agent/compiler.py`（`compile_urdf_report_maybe_timeout`、`_compile_worker`、`load_model_globals` 段）、`agent/tools/compile_model.py`、`pyproject.toml` 入口点；`agent/runner.py` 仅检索了函数定义；provider 内部与 `ToolRegistry` 细节未读。未运行代码（生成需要模型 API 密钥与 Python 3.12 环境）。

## 关联页面

- [From Parts to Sim](./paper-from-parts-to-sim.md)：将细组件和刚体links分离、预测并解析关节行为属性。

- [文字生成 CAD（Text-to-CAD）](../concepts/text-to-cad.md) — 自然语言到 **可制造/可编辑几何** 的另一条主流路线，与「程序化可关节网格资产」互补对照。
- [URDF-Studio](./urdf-studio.md) — Web 端机器人描述与导出工作流，可与「仿真就绪关节资产」下游衔接对照。
- [CAD Skills](./cad-skills.md) — **制造向 STEP + URDF skill** 的 Agent Skills 全链路；目标偏 B-rep/加工而非 Articraft 式可关节网格。
- [img2threejs](./img2threejs.md) — **图像→程序化 Three.js** Agent Skill；同属「程序化 agent」叙事，但目标是浏览器 WebGL prop，不是仿真就绪关节资产。
- [3D Gen Studio](./3dgenstudio.md) — **ComfyUI 网格生产编排**（Kanban/Graph/MCP）；产出静态 GLB/OBJ，与本页「可关节 + 验证闭环」目标不同。
- [ComfyUI](./comfyui.md) — 节点式生成引擎；3D Gen Studio 的运行时，本身也不产出仿真关节真值。
- [MuJoCo](./mujoco.md) — 常见刚体/关节仿真后端之一；项目页演示强调物理与 VR 交互叙事。
- [Sim2Real](../concepts/sim2real.md) — 资产几何与动力学一致性的总提醒。
- [PhysForge（论文实体）](./paper-physforge-physics-grounded-3d-assets.md) — **VLM 物理蓝图 + 扩散 KVI** 的学习式「仿真就绪关节资产」路线，与 Articraft 的 **程序化 agent** 形态对照。
- [Artisan](./artisan.md) — 在多智能体程序化生成链路中加入独立 Review 与物理仿真反馈，和 Articraft 形成直接方法对照。
- [PhysX-Omni](./physx-omni.md) — **VLM + 模板 RLE + TRELLIS** 统一三类物理 3D 与 **PhysXVerse** 数据引擎；项目页亦列 Articraft 等为生成对比基线。
- [SCULPT](./paper-sculpt-subtractive-3d-part-generation.md) — **TRELLIS.2 减法式纹理部件生成**；共享骨干生态但不含关节/物理仿真字段。
- [Agentic Real2Sim](./paper-agentic-real2sim.md) — 同属 **agentic VLM** 谱系，但单位是 **交互 episode→MuJoCo 孪生**，而非可关节网格资产库。[v5 核对归档](../../sources/papers/agentic_real2sim_arxiv_2607_19190.md) 已记录公开的六阶段转换管线与下游策略实验；其回放成功率、策略微调和六任务虚实相关性不能代作 Articraft 资产质量的指标。
- [AgentSTAR](./paper-agenticstar.md) — 同属 **代码化可关节几何 + agent harness**；AgentSTAR 从 **单目视频** 联合 **shape track**，Articraft 偏 **静态 sim-ready 资产生成**。
- [Video2DoorTraversal（论文实体）](./paper-video2door-traversal.md) — DoorTwin 在 Articraft 程序上叠加度量视频接地与参考视角 critic，用于轮足推门穿越（arXiv:2608.20251；代码待发布）。
- [LiteReality-Agent](./litereality-agent.md) — 房间级 scan→交互场景；init 阶段 **改编 Articraft** 生成 procedural 物体。
- [DiffGI](./paper-diffgi.md) — 学习式 **薄壳 geometry image** 生成；与 Articraft 的程序化关节资产在「网格从哪来」上互补。

- [机器人仿真场景生成](../methods/robot-simulation-scene-generation.md)：对照场景、资产与可运行性检查。
- [智能体规划与反馈执行](../methods/agent-planning-feedback.md)：对照任务分解、行动与反馈。

## 推荐继续阅读

- [Articraft 项目主页](https://articraft3d.github.io/)（Demo、Articraft-10K 子集、应用集成展示）
- [arXiv:2605.15187](https://arxiv.org/abs/2605.15187)（论文 PDF 与元数据）
- [articraft 代码仓库](https://github.com/mattzh72/articraft)

## 参考来源

- [Articraft 项目主页（原始资料）](../../sources/sites/articraft3d-github-io.md)
- [mattzh72/articraft 仓库（原始资料）](../../sources/repos/mattzh72-articraft.md)
- 源码核对（2026-11-02）：mattzh72/articraft@959f145，读过 `cli/main.py`、`agent/single_run.py`、`agent/harness.py`、`agent/compiler.py`、`agent/tools/compile_model.py`、`pyproject.toml`；时序图依据以上文件，未运行代码。（该仓库 README 标注已被 articraftresearch/Articraft 取代，本图依据的是本仓库代码。）
