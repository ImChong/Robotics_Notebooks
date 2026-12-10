---

type: entity
tags: [paper, robot-description, urdf, urdd, preprocessing, yale, apollo-lab, rust, bevy, three-js, collision-geometry, forward-kinematics, arxiv-2512-23135, linux-foundation]
status: complete
updated: 2026-12-10
original:
  - ../../sources/papers/urdd_beyond_urdf_arxiv_2512_23135.md
arxiv: "2512.23135"
code: https://github.com/Apollo-Lab-Yale/apollo-rust
related:
  - ./robot-viewer.md
  - ./urdf-studio.md
  - ./mujoco.md
  - ./pinocchio.md
  - ./isaac-gym-isaac-lab.md
  - ./robot-descriptions-py.md
  - ./urdf-files-dataset.md
  - ./paper-apollo-blender.md
sources:
  - ../../sources/papers/urdd_beyond_urdf_arxiv_2512_23135.md
  - ../../sources/repos/apollo-lab-yale-apollo-resources.md
  - ../../sources/repos/apollo-lab-yale-apollo-rust.md
  - ../../sources/repos/apollo-lab-yale-apollo-three-engine.md
  - ../../sources/repos/apollo-lab-yale-apollo-py.md
  - ../../sources/sites/apollo-lab-yale-apollo-resources-github-io.md
  - ../../sources/papers/apollo_blender_arxiv_2512_23103.md
summary: "URDD（Universal Robot Description Directory，arXiv:2512.23135）把从 URDF 等规格反复派生的 DOF 映射、链结构、凸分解与链路上形状近似等结果，整理成带版本号的 JSON/YAML 模块目录；配套 Rust/Bevy 生成与检视、Three.js 浏览器检视器及示例资产库，目标减少跨仿真/规划/控制栈的重复预处理与不一致。"
---

# URDD（Beyond URDF: Universal Robot Description Directory）

## 一句话定义

**URDD** 是 Klein-Seetharaman 与 Rakita 提出的 **机器人描述「派生层」**：保留 **URDF（等）原始规格** 的同时，把下游常算的 **结构化派生信息** 分模块写入 **目录树**（JSON / YAML 为主），使仿真、控制、规划、可视化等栈可以 **共享同一份预处理结果**，而不是各自解析 URDF 再各算一遍。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| URDF | Unified Robot Description Format | 统一机器人描述格式 |
| DoF | Degrees of Freedom | 自由度，人形通常 20–50+ 关节 |
| MuJoCo | Multi-Joint dynamics with Contact | 接触丰富的刚体物理仿真引擎 |
| MJCF | MuJoCo XML Format | MuJoCo 的模型与场景描述格式 |
| Isaac Gym | NVIDIA Isaac Gym | GPU 并行刚体仿真训练环境 |
| Isaac Lab | NVIDIA Isaac Lab | 基于 Omniverse 的机器人学习训练框架 |
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |

## 为什么重要

- **对准真实工程摩擦**：URDF 往往 **不直接给出** DOF 数、链上路径、凸分解几何、自碰撞可跳过对等，却几乎每个栈都要；URDD 试图把这类信息 **标准化为可交换资产**。
- **扩展方式不同**：新能力以 **新子目录 / 新模块文件** 加入并 **独立版本化**，降低「改单一巨型 XML 规格导致全局解析器连锁升级」的风险（与 URDF+ 等 **改规格本身** 的路线互补）。
- **可验证**：论文强调 **Bevy** 与 **浏览器** 两套检视器，让预处理结果对开发者可见，减少「黑盒离线脚本」带来的 silent error。

## 流程总览

```mermaid
flowchart LR
  subgraph in [输入]
    urdf["URDF 等\n原始规格文件"]
  end
  subgraph gen [离线生成]
    rust["Rust 预处理器\n解析 + 几何处理"]
    urdd["URDD 目录\n多模块 JSON/YAML\n+ 网格资产"]
    rust --> urdd
  end
  subgraph cons [消费端任选]
    sim["仿真 / 物理"]
    plan["规划 / 优化"]
    ctrl["控制 / IK-FK"]
    viz["可视化"]
  end
  urdf --> rust
  urdd --> sim
  urdd --> plan
  urdd --> ctrl
  urdd --> viz
```

## 核心机制（归纳）

### 模块化内容（示例）

论文与公开资产中可见的代表性模块包括（**完整 15 模块列表以作者维护文档为准**）：

- **URDF 模块**：把原始 URDF 信息转存为更易解析的 JSON/YAML。
- **DOF / Bounds**：自由度计数与关节↔DOF 向量映射、关节上下限。
- **Chain / Connections**：运动链父子关系与 link 对之间的路径，支撑 FK / Jacobian 等拼装。
- **Mesh 与 Link Shapes**：原网格与凸包、凸分解、OBB / 包围球等近似；并承载 **自碰撞跳过**、距离统计等 **碰撞管线友好** 元数据（论文与作者既有 Proxima / MeshPreprocessor 等工作对齐叙述）。

### 工具链

- **Rust**：批处理与单机构型生成、凸分解与网格导出、**Bevy** GUI 中编辑/验证 **碰撞跳过对**；支持将 **多个 URDD 组合** 成复合系统（论文图 2 叙事）。
- **JavaScript / Three.js**：`apollo-lab-yale.github.io/apollo-resources` 上提供 **零安装** 检视；模块来自 `Apollo-Lab-Yale/apollo-resources` 仓库公开目录结构。
- **Python**：论文给出基于模块拼装 FK 的极简消费示例；工程入口见 `apollo-py` 仓库（当前 README 较简，以仓内演进为准）。
- **Blender 出版渲染**：同仓 `apollo_py_blender.ChainBlender` 把 URDD 链送进离线渲染，见 [APOLLO Blender](./paper-apollo-blender.md)（arXiv:2512.23103）。

### 评测结论（量级）

在论文给出的 **笔记本配置** 与 **五台代表机型** 上，完整 URDD 生成时间为 **约 21–90 s** 量级；磁盘占用相对「仅 URDF + 原网格」显著增大，但换来 **可重复使用的派生几何与拓扑资产**（详见论文表 I–II）。

## 结论

**URDD 不去改 URDF 规格本身，而是在其上加一层带版本号的「派生产物」目录——用磁盘占用与再生成成本，换掉各栈各自重复预处理与结果不一致。**

- 被标准化的正是 URDF **不直接给出、却几乎人人都要算** 的东西：DOF 计数与关节↔DOF 映射、链上路径、凸分解与 OBB/包围球近似、自碰撞跳过对等。
- 扩展方式是关键设计取舍：新能力以 **新子目录 / 新模块文件** 独立版本化加入，避免「改单一巨型 XML 导致全局解析器连锁升级」。
- 可见性被当成正确性手段：Bevy GUI 与 Three.js 浏览器两套检视器让预处理结果对开发者可核对，减少黑盒离线脚本的 silent error。
- 成本侧交代得诚实：五台代表机型完整生成约 **21–90 s** 量级，磁盘占用相对「仅 URDF + 原网格」显著增大，因此流水线必须自带缓存失效 / 再生成策略。
- 定位与 URDF+ / Extended URDF 等 **规格层扩展正交互补**，不是又一种 XML 替代格式；权威模块集合以作者维护文档为准，本页不复制枚举。

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant A as 机器人资源页面
  participant B as ThreeEngine
  participant C as visualize_robot
  participant D as apollo-resources
  A->>B: 初始化三维查看器
  A->>C: 传入从下拉菜单选中的型号
  C->>D: 查询车型目录并装载模型
  C->>B: 显示机器人的几何和姿态
```

以 URDD 关联的 Apollo Three Engine 资源加载例程为例。图覆盖公开浏览器可视化，论文所引 Rust 仓当前未取得。

> 核对依据（2026-12-07）：[`Apollo-Lab-Yale/apollo-three-engine@f3c72f51`](https://github.com/Apollo-Lab-Yale/apollo-three-engine/tree/f3c72f51ded3a05d7b2d8420c9c9f5384a3b49b4) 的 [`html/test/robot_visualization_test.html`](https://github.com/Apollo-Lab-Yale/apollo-three-engine/blob/f3c72f51ded3a05d7b2d8420c9c9f5384a3b49b4/html/test/robot_visualization_test.html)、[`js/utils/utils_robots_visualization.js`](https://github.com/Apollo-Lab-Yale/apollo-three-engine/blob/f3c72f51ded3a05d7b2d8420c9c9f5384a3b49b4/js/utils/utils_robots_visualization.js)。

## 常见误区或局限

- **不是又一个单一 XML 替代格式**：输入仍可主要是 URDF；URDD 是 **派生产物**，与 URDF+ / Extended URDF 等 **规格层扩展** 正交互补。
- **体积与新鲜度**：含凸分解与多格式网格时目录变大；模块 **版本标签** 意味着流水线需要 **缓存失效 / 再生成策略**。
- **权威模块集合**：以作者公开文档（论文脚注中的 Notion 文档入口）为准，本页不复制其模块枚举全文。

## 工程实践

- **以派生目录消除重复几何计算：** 通过 `apollo-rust` 一次性预处理 URDF/MJCF 导出凸包分解、OBB 近似、关节映射与连杆关系树，再由下游仿真、运动学规划、渲染与网页端直接按统一 JSON/YAML 模块消费。

## 关联页面

- [Robot Viewer](./robot-viewer.md)（浏览器侧多格式模型检视）
- [URDF-Studio](./urdf-studio.md)（URDF 编辑与多格式导出）
- [MuJoCo](./mujoco.md)（MJCF 作为另一仿真侧描述栈，可与 URDD「数据预处理层」对照理解）
- [Pinocchio](./pinocchio.md)（常见「URDF → 模型对象 → 动力学/几何」库路线）
- [Isaac Gym / Isaac Lab](./isaac-gym-isaac-lab.md)（大量工作流仍以 URDF/MJCF 导入为起点）
- [URDF Files Dataset](./urdf-files-dataset.md)（冻结的原始 URDF 语料；URDD 是派生产物层）
- [robot_descriptions.py](./robot-descriptions-py.md)
- [机器人描述目录选型](../comparisons/robot-description-catalogs.md)
- [APOLLO Blender](./paper-apollo-blender.md) — 同实验室把 URDD 送进 Blender 出论文图
- [Robot Model Description and Asset Integration · 机器人模型描述与资产接入](../methods/robot-model-description-workflow.md)：将 URDF 派生的自由度映射、运动链与碰撞近似固化为统一目录模块以接入下游工具链。
- [Robot Simulation Integration · 机器人仿真环境集成](../methods/robot-simulation-integration.md)：让不同仿真器与规划控制栈共享同一套预处理模型与碰撞几何资产以减少解析差异。

## 推荐继续阅读

- Klein-Seetharaman & Rakita, *Beyond URDF: The Universal Robot Description Directory for Shared, Extensible, and Standardized Robot Models*, [arXiv:2512.23135](https://arxiv.org/abs/2512.23135)
- 浏览器演示与资产布局：<https://apollo-lab-yale.github.io/apollo-resources/>
- 预处理与示例输出入口：<https://github.com/Apollo-Lab-Yale/apollo-rust>

## 实验与评测

- 量化指标、消融与 sim2real / 实机结果见 **原文 PDF** 与 [参考来源](#参考来源)；本页正文侧重方法结构与知识库交叉引用。

## 与其他工作对比

- 正文已给出与相邻路线 / baseline 的 **定性对照**；定量表格与 ablation 见原文（[参考来源](#参考来源)）。

## 参考来源

- [URDD 论文摘录](../../sources/papers/urdd_beyond_urdf_arxiv_2512_23135.md)
- [apollo-resources 仓库归档](../../sources/repos/apollo-lab-yale-apollo-resources.md)
- [apollo-rust 仓库归档](../../sources/repos/apollo-lab-yale-apollo-rust.md)
- [apollo-three-engine 仓库归档](../../sources/repos/apollo-lab-yale-apollo-three-engine.md)
- [apollo-py 仓库归档](../../sources/repos/apollo-lab-yale-apollo-py.md)
- [apollo-resources GitHub Pages 站点归档](../../sources/sites/apollo-lab-yale-apollo-resources-github-io.md)
