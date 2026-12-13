---
type: entity
project_id: nvidia-simready-central
project: https://huggingface.co/spaces/nvidia/simready-central
code: https://github.com/NVIDIA-Omniverse/simready-central
original: ../../sources/sites/nvidia-simready-central.md
status: complete
updated: 2026-12-14
tags:
  - entity
  - nvidia
  - simulation
  - simready
  - openusd
  - sim-assets
  - robotics
  - physical-ai
  - agent
topic: [simulation, sim2real]
related:
  - ./nvidia-physical-ai-datasets.md
  - ./lightwheel-simready.md
  - ./nvidia-omniverse.md
  - ./isaac-sim.md
  - ./isaac-lab.md
  - ./embodichain.md
  - ../concepts/sim2real.md
  - ../../roadmap/depth-real2sim.md
sources:
  - ../../sources/sites/nvidia-simready-central.md
  - ../../sources/repos/nvidia-simready-central.md
  - ../../sources/datasets/nvidia-simready-assets.md
  - ../../sources/blogs/nvidia-simready-pick-and-place.md
summary: "NVIDIA SimReady Central：Hugging Face 上免费、无需门控的 2,000+ SimReady OpenUSD 仿真资产入口；聚合 OEM/供应商数据集，支持 USD Search 与 Agent 发现、组装场景，资产许可证按包核对。"
institutions:
  - nvidia
---

# NVIDIA SimReady Central · 仿真就绪资产库

**NVIDIA SimReady Central** 是 NVIDIA 面向机器人仿真与 AI 工厂数字孪生的 **SimReady OpenUSD 资产发现与提交体系**：Hugging Face 上的公开入口汇集多个 OEM 和资产供应商的数据集；GitHub 提供审核清单的只读镜像及本地索引示例，提交在 Hugging Face 的贡献者仓库办理。它不是一套统一制作、统一许可的游戏素材包，也不是 NVIDIA 自己拥有全部模型的单一资产仓库。

## 一句话定义

**把可仿真的 3D 资产按 OpenUSD 与仿真属性组织起来，让开发者和 Agent 能检索、筛选并组合进机器人或工厂仿真场景。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| SimReady | Simulation-Ready | 为指定仿真用例准备了相应结构与属性的资产；支持字段由 profile 决定 |
| USD / OpenUSD | Universal Scene Description | 描述、组合 3D 场景和资产的开放框架 |
| OEM | Original Equipment Manufacturer | 向库提交设备资产的设备制造商 |
| HF | Hugging Face | 托管 SimReady 数据集及资产包的开放平台 |
| USD Search | Universal Scene Description Search | 用关键词或自然语言检索 OpenUSD 资产的服务 |
| AI | Artificial Intelligence | 本页语境中，指协助搜索资产和编排仿真场景的 Agent 工作流 |

## 为什么重要

- **仿真资产不仅要有几何。** 机器人接触任务还需要碰撞形状、质量、摩擦、关节等信息；用于合成数据时也可能需要语义标签、材质和传感器属性。SimReady profile 把特定工作流需要的条件写成可验证约定。
- **资产供给跨厂商。** 开发者可在一个搜索入口发现机器人手臂、夹爪、仓储设备、货架、冷却设备等资产，再按需要组合到场景里。
- **Agent 能参与资产准备。** 官方示例中，Agent 根据任务与空间约束查找合适资产、生成场景组装脚本和预览；人工仍需要检查场景结果与任务参数。

## 流程总览

### 资产从来源到仿真场景

```mermaid
flowchart LR
  OEM["OEM / 资产供应商数据集"] --> HF["Hugging Face 资产包"]
  HF --> SEARCH["USD Search / SimReady Central"]
  SEARCH --> AGENT["开发者或 Agent 选择并组合"]
  AGENT --> SCENE["OpenUSD 仿真场景"]
  SCENE --> SIM["Isaac Sim / 支持的仿真工作流"]
```

### 资产 profile 与工作流

资产是 OpenUSD 场景的一部分。NVIDIA 的 SimReady Foundation 为不同用例定义规范和 profile；资产是否包含碰撞几何、物理参数、关节结构、语义标签或传感器属性，取决于该资产及其 profile。使用者应选择与目标仿真任务匹配的资产，并在相应运行时验证属性是否可用。

| 资产信息 | 可支持的工作 |
|----------|--------------|
| 碰撞几何、质量、摩擦 | 接触与物理仿真 |
| 关节结构与限位 | 机器人或设备的铰接运动 |
| 语义标签 | 物体识别与带标注的合成数据 |
| 材质与传感器属性 | 场景渲染及相应传感器仿真 |

### Agent 场景编排

NVIDIA 公告给出的典型流程是：按任务描述检索资产 → 将资产引用到 OpenUSD stage → 生成场景组装代码 → 配置操作任务 → 渲染预览供人检查。示例面向 Isaac Sim 中的仓储抓取和 AI 工厂布局；这说明它支持 Agent 辅助仿真工作流，不等于资产能自动变成任意游戏引擎里的即用素材。

### NVIDIA/SimReady Assets 数据集实例

Hugging Face 上的 [NVIDIA SimReady Assets 数据集](https://huggingface.co/datasets/nvidia/simready-assets)是该生态中的**一个具体数据集**，不能与包含多家 OEM 供应商的 SimReady Central 全部库混为一谈。

- **2026-11-21 页面快照：** 2,919 个 **3D Assets（USD）**、518 GB 总文件大小；Dataset Viewer 已禁用。页面展示的 **1,731,953 Downloads last month** 是“最近一个月下载量”，不是项目成立以来的累计下载次数，也不是资产数量。
- **许可：** 该特定数据集卡片当前标注 `cc-by-4.0`；其他 OEM 的数据集及单个包各自确定许可，仍须核对包内记录。
- **物理覆盖：** 不能从“SimReady”名称推断每件资产都含有准确的质量、重心、摩擦和关节驱动配置；应读取 profile、验证报告、benchmark 并在目标运行时测试。

## 源码运行时序图

下面是官方 GitHub 仓库明确提供的**本地资产目录构建流程**，不是 SimReady Central 服务端检索实现，更不是机器人训练代码。按 [c6ed8dd 固定源码](https://github.com/NVIDIA-Omniverse/simready-central/tree/c6ed8dddf0fad6490f60eb690e2f5fa6830cee96) 静态核对，它依次使用仓库的 `docs/index-to-library-guide.md`、`docs/examples/index_to_library.py` 与 `docs/examples/library_page.py`。

```mermaid
sequenceDiagram
  autonumber
  participant User as "开发者"
  participant CLI as "simready-manage"
  participant HF as "Hugging Face 固定版本包"
  participant Index as "index_to_library.py"
  participant Verify as "WorkspaceManager.verify()"
  participant Page as "library_page.py"
  User->>CLI: "pull --from-file submissions/..."
  CLI->>HF: "按提交 SHA 下载各资产包"
  HF-->>CLI: "USD、包定义与验证/benchmark sidecar"
  CLI-->>User: "workspace/ 与 manifest.csv"
  User->>Index: "传入 workspace 和 submission-file"
  Index->>Verify: "读取 manifest 与 sidecar 验证结果"
  Verify-->>Index: "逐资产验证和 benchmark 记录"
  Index-->>User: "library.json"
  User->>Page: "读取 library.json"
  Page-->>User: "library.html 许可/验证/基准结果浏览页"
```

关键复现路径是先使用 `simready-manage pull --no-convert` 保留源包，再由两个示例 Python 脚本生成 `library.json` 和 `library.html`。官方示例明确可能包含失败的验证、未通过的 grasp-and-lift 或被跳过的 Newton drop 测试；**被收录或可检索不等于全部运行时测试通过**。

## 工程实践

| 目标 | 做法 |
|------|------|
| 搜索资产 | 使用 [SimReady Central Hugging Face Space](https://huggingface.co/spaces/nvidia/simready-central) 搜索词或描述所需资产 |
| 搭建场景 | 按目标任务选 profile 匹配的资产，组合到 OpenUSD 场景，再在 Isaac Sim 或兼容运行时验证 |
| Agent 辅助 | 给出资产类别、空间约束和任务要求，让 Agent 搜索、编写组装脚本并输出预览；检查脚本、版本和场景结果 |
| 提交 OEM 资产 | 通过 [Hugging Face 贡献者仓库](https://huggingface.co/datasets/nvidia/simready-central-library) 办理 onboarding 并提交审核；GitHub 镜像不收 PR |
| 复现和引用 | 记录数据集、资产包版本、profile 与运行时版本；保留固定来源以便重建场景 |

### Isaac Sim 抓放示例

[NVIDIA 官方教程](../../sources/blogs/nvidia-simready-pick-and-place.md)使用 UR17G、Robotiq 2F-140 和饮料罐：先下载完整的版本化资产包，再组装机械臂与夹爪，检查关节限位和驱动，最后配置控制并试跑。教程里的机械臂和夹爪分别附 Robot-Body 4.0.0 与 Robot-Gripper 3.0.0 验证报告。单件资产通过 PhysX 驱动检查，不代表装配后能稳定抓取，更不代表已生成可用于训练的数据。

## 资产验收与真实性检查

根据既有归档记录与 [NVIDIA 当前提交说明](https://huggingface.co/datasets/nvidia/simready-central-library#submit-assets)，资产提交需提供包定义、license、固定 Hugging Face 提交 SHA、校验文件清单、profile 验证报告和 benchmark 证据。其人工审查阶段还会检查资产能否在 Isaac Sim 中打开，以及物理资产在 PhysX 简单落体测试中是否异常穿透或解体。

用于机器人操作前，建议执行：核对质量/惯量/摩擦数量级 → 检查关节轴、限位与驱动参数 → 检查 collision shape → 查看 profile 必选项和 `validation.passed` → 在实际 Isaac Sim/PhysX 或目标引擎做 drop、开合与抓取测试。对于关节 drive 为零或质量量级异常的传闻，应先锁定**具体资产名、版本、USD 字段和 issue**，避免未经核实地记为官方承认的缺陷。

## 开放状态

- **资产发现入口：** 官方称 Hugging Face 库免费且无需门控，公告发布时列出 2,000 多个资产。
- **来源：** 资产由多个 OEM 和资产供应商通过各自 Hugging Face 数据集提供；不要把集合入口误写成单一 NVIDIA 自制资产集。
- **代码：** [SimReady Central GitHub 仓库](https://github.com/NVIDIA-Omniverse/simready-central)公开，仓库中 NVIDIA 编写的代码采用 Apache-2.0；当前是审核清单的只读镜像，附本地资产目录工具；OEM 提交、更新和删除都走 Hugging Face 上的贡献者仓库。
- **许可：** Apache-2.0 只覆盖 GitHub 仓库的代码，不自动覆盖资产。NVIDIA `nvidia/simready-assets` 数据集页面标注 CC BY 4.0，但其他提供方需逐包核对来源、元数据和商业使用条款。
- **地区及浏览器范围：** [NVIDIA 文档（2026-11-19 更新）](https://docs.omniverse.nvidia.com/simready/latest/simready-central.html)指出：所有通过审核的许可类型可进入 Hugging Face 搜索/SimReady Central 浏览入口，但面向中国分发及 Isaac Sim 内置资产浏览器仅支持符合要求的 CC BY 4.0 资产。
- **提交权限：** OEM 提交需 onboarding 和协作者权限；公开浏览与搜索不等于开放提交。

## 局限与风险

- **用途边界：** 官方定位是机器人仿真、Physical AI 训练环境与 AI 工厂数字孪生。可用 OpenUSD 不代表每个资产都能无修改导入 Unreal、Unity 或任意游戏管线。
- **属性不保证齐全：** SimReady profile 与资产能力各异；先检查 profile、碰撞与物理字段，再用于操作或训练。
- **许可不统一：** 资产库跨多个供应商与数据集，需逐项审查 license；不可仅凭“免费/开放入口”推断可以商业再分发。
- **运行时需匹配：** OpenUSD 表达、SimReady profile 与物理运行时共同决定可用性，跨仿真器时应验证物理属性和行为。
- **与 Lightwheel 同名体系区分：** [Lightwheel SimReady](./lightwheel-simready.md) 是光轮自己的资产产品与物理测量体系；NVIDIA SimReady Central 是多方资产发现和 OEM 提交审查入口，两者有关联生态但不是同一个产品或单一许可证。

## 传播数据与 ABB 案例的证据边界

- **下载量：** 2026-11-21 Hugging Face 数据集显示最近一个月 **1,731,953 次下载**；可验证“月下载破百万”，不能推成上线两日累计百万。关于“上线两天即 Hugging Face 趋势第一”，本次未找到可以复核日期/排行的官方历史榜单证据。
- **社区瑕疵：** “货架质量 3 吨”“抽屉 drive 为零”“官方承诺下一版修复”等具体说法，本次未找到可定位资产版本和维护者回复的一手 issue 或修复记录，**暂不作为已核实事实**；参见上文逐资产检查方法。
- **ABB 99%：** [ABB 2026-03-09 官方新闻稿](https://www.abb.com/global/en/news/134030/prsrl-abb-robotics-partners-with-nvidia-to-deliver-industrial-grade-physical-ai-at-scale)将“最高 99%”归于 **RobotStudio HyperReality 集成 NVIDIA Omniverse** 的合作与 Foxconn 试点，时间早于 2026-10-21 SimReady Central 公告；不能解读为使用本资产库得到的通用 sim-to-real 精度，更不能据此保证单件资产的动力学准确性。

## 关联页面

- [NVIDIA Physical AI 数据集](./nvidia-physical-ai-datasets.md) — NVIDIA Hugging Face 数据与资产集合；SimReady Central 提供更专门的仿真资产发现/提交入口。
- [Lightwheel SimReady](./lightwheel-simready.md) — 光轮自有的测量、生成和资产库体系；商业产品与开放资产子集并存。
- [NVIDIA Omniverse](./nvidia-omniverse.md) — OpenUSD 与仿真生态。
- [Isaac Sim](./isaac-sim.md) / [Isaac Lab](./isaac-lab.md) — 场景仿真与机器人学习工作流。
- [EmbodiChain](./embodichain.md) — 另一套使用 SimReady/生成式资产准备仿真环境的机器人软件栈。
- [Sim2Real](../concepts/sim2real.md) — 仿真场景与真实部署之间的差距和验证问题。
- [Real2Sim 纵深路线](../../roadmap/depth-real2sim.md) — Stage 2 中的物性、关节化与可仿真资产验收。
- [Robot Model Description and Asset Integration · 机器人模型描述与资产接入](../methods/robot-model-description-workflow.md)：对照机器人模型描述与资产接入流程，了解 SimReady OpenUSD 资产包的物理属性、profile 与接入核验要求。
- [Robot Simulation Scene Generation · 机器人仿真场景生成](../methods/robot-simulation-scene-generation.md)：参考机器人仿真场景生成方法，理解如何检索 SimReady 资产并由人工或 Agent 组合成可重置、可复核的仿真场景。

## 相关研究与项目补充

- [chemlab-assets](./chemlab-assets.md) — 零件级关节、行为契约与可操作仿真资产。

## 参考来源

- [NVIDIA Isaac Sim 抓放教程归档](../../sources/blogs/nvidia-simready-pick-and-place.md)
- [NVIDIA SimReady Central 官方公告归档](../../sources/sites/nvidia-simready-central.md)
- [NVIDIA SimReady Assets 数据集归档](../../sources/datasets/nvidia-simready-assets.md)
- [NVIDIA-Omniverse/simready-central 仓库归档](../../sources/repos/nvidia-simready-central.md)

## 推荐继续阅读

- [NVIDIA/Hugging Face：SimReady Central 公告](https://huggingface.co/blog/nvidia/simready-central-assets-robotics-ai-factories)
- [SimReady Central 资产搜索](https://huggingface.co/spaces/nvidia/simready-central)
- [NVIDIA SimReady Assets 数据集](https://huggingface.co/datasets/nvidia/simready-assets)
- [SimReady Foundation v2026.04.0](https://nvidia.github.io/simready-foundation/2026.04.0/guides/getting_started.html) — 规范、profile 与校验工具
- [USD Search](https://github.com/NVIDIA-Omniverse/usd-search) — OpenUSD 资产检索组件
- [SimReady Central 贡献者提交说明](https://huggingface.co/datasets/nvidia/simready-central-library#submit-assets) — 包、验证与 benchmark 审核规则
- [ABB Robotics × NVIDIA 官方新闻稿](https://www.abb.com/global/en/news/134030/prsrl-abb-robotics-partners-with-nvidia-to-deliver-industrial-grade-physical-ai-at-scale) — 99% 指标的真正来源
