---
type: entity
tags: [paper, survey, loco-manipulation, whole-body-control, whu, fudan, hku, uw-madison, nus, tongji, tsinghua]
status: complete
updated: 2026-12-24
arxiv: "2612.37522"
project_id: whole-body-coordination-mobile-manipulation-arxiv-2612-37522
project: https://captain-robotics.github.io/mobile-manipulation-survey/
code: https://github.com/captain-robotics/mobile-manipulation-survey
summary: "以 Planning/Acting/Controlling 三类功能划分移动操作中全身协调的职责，并联系异构数据、坐标系、动作表示、评测与产业应用，不假定必须有三个独立模块。"
original:
  - ../../sources/papers/whole_body_coordination_mobile_manipulation_arxiv_2612_37522.md
sources:
  - ../../sources/papers/whole_body_coordination_mobile_manipulation_arxiv_2612_37522.md
  - ../../sources/sites/mobile-manipulation-survey.md
  - ../../sources/repos/mobile-manipulation-survey.md
related:
  - ../concepts/whole-body-coordination.md
  - ../concepts/whole-body-control.md
  - ../tasks/loco-manipulation.md
  - ../tasks/manipulation.md
  - ../methods/robot-agent-harness.md
  - ./paper-supersonic.md
  - ./paper-mobilerua.md
---

# Whole-Body Coordination in Mobile Manipulation：何时需要、如何实现及价值

[论文](https://arxiv.org/abs/2612.37522) · [双语项目页](https://captain-robotics.github.io/mobile-manipulation-survey/?lang=zh) · [GitHub 综述站点](https://github.com/captain-robotics/mobile-manipulation-survey)

## 一句话定义

将移动和手部操作之间的空间、时序与接触依赖拆成规划、动作生成、实时控制三个可跨模块分配的功能，以比较异构机器人如何解决同一协同问题。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| PAC | Planning, Acting, Controlling | 规划、动作生成和实时控制功能 |
| WBC | Whole-Body Control | 全身动作/力分配及跟踪 |
| TAMP | Task and Motion Planning | 联合任务选择与运动可行性 |
| EEF | End Effector | 末端执行器 |
| TCP | Tool Center Point | 工具中心点坐标 |
| VLA | Vision-Language-Action | 视觉语言条件下动作预测 |
| WAM | World-Action Model | 世界预测与动作模型 |

## 核心信息

| 项目 | 内容 |
|---|---|
| 作者 | Douyu Wu、Yinghua Hong、Gengxiong Zhuang（共同第一作者）等，Xiaoqing Ye 通讯作者 |
| 机构 | 武汉大学（Wuhan University）、复旦大学（Fudan University）、香港大学（HKU）、威斯康星大学麦迪逊分校（University of Wisconsin–Madison）、新加坡国立大学（NUS）、同济大学（Tongji University）、清华大学（Tsinghua University） |
| 版本 | arXiv v1，2026-12-22，92 页，附录 A–D |
| 范围 | 轮式、足式及混合本体；148 数据条目、42 基准、63 产业发布条目 |
| 开放状态 | 官方站点源码、文献目录可获取；不能据此视作统一机器人模型或训练评测代码 |

## 为什么重要

抓住门把手不等于能将门全部拉开：起始站姿可能耗尽手臂余量，要在移动底盘时保持抓握与末端路径。单独提高走路或抓取成功率，仍不能证明整个任务可行。PAC 对控制工程的价值是要求说明每一层实际决定了哪些变量，何处留下自由度与反馈。

## 核心原理

| 功能 | 输入 → 决策 | 主要路线 |
|---|---|---|
| Planning | 目标、场景、技能 → 子任务、起始位姿、可行性 | 显式 TAMP/搜索/优化；工具与代码型智能体 |
| Acting | 子目标、观测 → 参考动作序列、底盘与手的相对时序 | 视觉运动策略、VLA、WAM、LLM 动作工具 |
| Controlling | 机器人状态、参考动作及接触/动力学约束 → 实时身体命令 | 模型 WBC、学习 WBC、模型分配加学习步态 |

PAC 不是固定三模块：MobileRUA 类型的智能体可以由工具做动作生成；π0.5 型策略可以低频推理子任务、高频给动作块；HoMeR 约束 IK 负责当前分配，而 UMI-on-Legs 生成未来步态，后者同时承担部分 Acting。手部目标越稀疏，下游生成身体运动的自由度与职责越大；反之直接给底盘、臂、手命令可明确时序，却让上游担负协调学习。

### 数据与动作契约

- 遥操作的物理状态和命令通常最匹配目标机器人，但成本高；传感人体示范便于采集，需考虑人体/机器差异；普通视频适合语义、视觉或重建运动，不天然测量力；仿真可大量改变条件，仍须校准物理与执行器。
- 规范化应区分指令与实测、相机曝光与关节状态、时钟偏差与物理延迟；动作轨迹不能只保留成功，失败恢复可提供独特监督。
- 刚体坐标变换例：以 chunk 起点底盘 B_t 表达未来末端 E_s，T(B_t←E_s)=T(B_t←B_s)·T(B_s←E_s)；若未来每帧底盘坐标为参考，手臂固定时手相对坐标不变，两者不是同一个动作表述。与世界、TCP、物体、相机坐标的选择一起记录参考时刻。
- 区分逐步 delta（误差可累积）、chunk-relative（共享起点测量误差）、absolute；关节物理 DoF、任务空间维度与 latent/padding 编码宽度互不等价。比如表 B.1 Mobile ALOHA 有 16D 动作、GR00T N1.7 在所列 G1 仿真配置 35/132（身体相关命令/完整空间）、SONIC/CHAMP 78D 包含 64D 身体潜码与 14D 双手参数，不能按数值大小判断控制精度。

## 流程总览

```mermaid
flowchart TD
  G["任务与几何接触约束"] --> P["Planning 决定子任务与站位"]
  P --> A["Acting 生成手与底盘的参考"]
  A --> C["Controlling 闭环分配运动与力"]
  C --> R["机器人与物体交互"]
  R -->|"当前观测及完成证据"| P
  R -->|"本体和接触反馈"| C
  D["遥操作 人体传感 视频 仿真"] --> Q["筛选 对齐 重建 适配 标注 验证"]
  Q --> E["观测与动作空间设计"]
  E --> A
  R --> M["完成 效率 安全 精度 适应性"]
  M -->|"诊断哪层失效"| P
```

这是依据论文 PAC 功能与数据分析整理的责任图，而不是作者推出一套新的 PAC 控制算法。

## 源码运行时序图

公开的是**综述网站代码**，不是表中方法的统一机器人执行器。以下为固定版本 app.js 的网页数据运行流。

```mermaid
sequenceDiagram
  participant B as 浏览器 index.html
  participant A as app.js init
  participant J as 静态 JSON 文件
  participant V as 图表渲染函数
  B->>A: 页面加载与初始化
  A->>J: fetch papers.json tables.json timeline-nodes.json
  J-->>A: 文献 评测 数据和时间线元数据
  A->>A: 建立 PAPERS_BY_ID 及 timeline 映射
  A->>V: renderDatasetGroups 和 renderBenchmarksTable
  V-->>B: 可查阅的目录与图表
```

项目站点的 [scripts/build_data.py](https://github.com/captain-robotics/mobile-manipulation-survey/blob/8d3d00494bd752feec88e97c8c1a83265b0c4a3c/scripts/build_data.py) 从 Overleaf 源文档/文献库产生两份 JSON，不训练或者运行机器人策略。

## 实验与评测

综述汇总已有论文，不提供新策略实测结果。42 基准中，40 个测成功率，23 个测进度，16 个测耗时，7 个测碰撞，4 个测稳定性，10 个测鲁棒；40 个成功率基准中有 29 个两类安全指标都未测。不能以最终完成代替全过程稳定与安全。

## 七类代表能力的基准结果与比较口径

| 七类代表能力，原文 Fig.13 和表 C.1 | 作者汇总的最高结果/比较 | 条件 |
|---|---|---|
| 长时程规划 | GPT-Ada 60.8% / IF1001 41.2% | BEHAVIOR-1K 2026，100 任务 |
| 主动感知 | GPT-6-Astra 40.0% | RMMBench 无 BEV 地图，仅代理指标 |
| 记忆 | HMAP 24.2% / π0.5 16.2% | RoboCasa-Mem 9 任务；剔除 TempReport 差距缩至约 1pp |
| 精细操作 | XR-1 31.3% | HumanoidDojo-Dex 四任务，不使用触觉 |
| 全身协调 | WB-WAM 55.67% / π0.5 40.0% | LocoMan 15 任务×20，统一 SONIC 低层；四项跪地拾物后起身 7/80、8/80 |
| 人机合作 | Plan-Pop3 71.79% | Habitat3.0 模拟伙伴及 oracle skills，换学习技能约 21.4% |
| 泛化 | GPT-6-Astra 46.2% / OpenWAM-α、InternW0-Δ 44.6% | EBench Mix 含 19 移动和 7 桌面任务，混合接口 |

七组仅三个设置具备 agent/non-agent 双侧结果，不能由雷达图判断工具通才必胜动作原生专家。不同本体、底层控制器、动作接口、评分与试验次数须逐项核对。产业目录中受控 Demo、现场试点、日常部署的证据等级分开，亦非标准化结果。

## 结论

该综述适合做任务接口和评测设计的查阅地图，真正的全身协调能力须由针对任务耦合的过程证据检验。

- 在具体任务中先标出哪些站位、运动与接触要求相互约束，再定义 PAC 责任。
- 对每一层记录观测、输出字段、频率、坐标系、单位、参考时刻及执行器权威范围。
- 训练数据保留底盘与双臂的同步、命令、实测响应及接触信息，明确人体视频不含哪些监督。
- 测试同一拉门任务的易站位、狭窄站位及必须接触中移步三档，并固定起点或单独扰动一项，以定位具体协调机制贡献。
- 不把受控演示、单套仿真结果与真实长期部署混为一种证据。

## 工程实践

读论文时先看 Fig.3 PAC 机制图、Fig.9 数据清洗、Fig.11–12 坐标和编码，附录 B 查各动作字段，表 C.1 查每个 SR 的出处与接口。面向 SDK 用统一时间戳记录底盘、手臂与物体轨迹、接触力、任务阶段和中断；同接口复放评测，避免更换上层模型时隐式改变底层控制器条件。

## 局限与风险

综述引用论文、模型卡及公开产业材料，未复现所有被引结果，横向差异混入多种条件。数据表时长与计数并不保证公开全量、互相独立或动作标签可靠。引用网站可视化、静态目录不等同于评测源码及再分发许可。PAC 是功能层的概念分类，不必硬映射为所有 S0/S1/S2 架构的运行频率。

## 关联页面

- [Whole-Body Coordination](../concepts/whole-body-coordination.md)
- [Whole-Body Control](../concepts/whole-body-control.md)
- [Loco-Manipulation 任务地图](../tasks/loco-manipulation.md)
- [Manipulation 任务地图](../tasks/manipulation.md)
- [Robot Agent Harness](../methods/robot-agent-harness.md)
- [SuperSONIC](./paper-supersonic.md)
- [MobileRUA](./paper-mobilerua.md)
- [Loco-Manipulation 纵深路线](../../roadmap/depth-loco-manipulation.md)

## 参考来源

- [v1 原论文全读归档](../../sources/papers/whole_body_coordination_mobile_manipulation_arxiv_2612_37522.md)
- [官方双语项目页核对](../../sources/sites/mobile-manipulation-survey.md)
- [网站源码与数据入口核对](../../sources/repos/mobile-manipulation-survey.md)

## 推荐继续阅读

- [原文 v1 PDF，尤其 §3、§5、§6 与附录](https://arxiv.org/pdf/2612.37522v1)
- [项目页：动作空间目录](https://captain-robotics.github.io/mobile-manipulation-survey/#action-catalog)
