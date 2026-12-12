---
type: entity
project_id: affordcraft-task-ready-simulation-assets
tags:
  - paper
  - simulation-assets
  - articulated-objects
  - real2sim
  - retrieval
status: complete
updated: 2026-12-12
arxiv: "2610.06643"
project: https://affordcraft.github.io
code: https://github.com/AffordCraft/AffordCraft
related:
  - ../methods/crisp-real2sim.md
  - ../concepts/simulation-evaluation-infrastructure.md
  - ../concepts/robot-simulation-three-layers.md
  - ../overview/embodied-station-2026-10-13-34-papers-technology-map.md
original:
  - ../../sources/papers/affordcraft_task_ready_simulation_assets_arxiv_2610_06643.md
sources:
  - ../../sources/papers/affordcraft_task_ready_simulation_assets_arxiv_2610_06643.md
  - ../../sources/repos/affordcraft_task_ready_simulation_assets.md
  - ../../sources/sites/affordcraft-task-ready-simulation-assets.md
  - ../../sources/blogs/wechat_embodied_station_34_papers_mulligan_2026-10-13.md
summary: "AffordCraft（arXiv:2610.06643）：根据图像与任务检索已有铰接资产并适配外观，保留部件与关节；能力依赖资产库覆盖。"
---

# AffordCraft（arXiv:2610.06643）

**AffordCraft**（*AffordCraft: Scalable Construction of Task-Ready Simulation Assets from Single Images*，[arXiv:2610.06643](https://arxiv.org/abs/2610.06643)，[项目页](https://affordcraft.github.io)，[代码](https://github.com/AffordCraft/AffordCraft)）来自 [具身智能小站 2026-10-13 盘点](../../sources/blogs/wechat_embodied_station_34_papers_mulligan_2026-10-13.md)，属「世界模型与仿真」组。

## 一句话定义

**根据图像与任务检索已有铰接资产并适配外观，保留部件与关节；能力依赖资产库覆盖。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Real2Sim | Real to Simulation | 真实到仿真 |
| URDF | Unified Robot Description Format | 资产/机器人描述格式 |
| Afford. | Affordance | 可操作性 |

## 为什么重要

- 从照片得到可操作仿真资产是扩展仿真训练的瓶颈。
- 开源结论：**已开源**（步骤 2.5，2026-10-14）。仓库可达。
- 同期同组工作见 [失败导向采集与可组合世界动作模型：具身智能小站 10-13 期 34 篇阅读坐标](../overview/embodied-station-2026-10-13-34-papers-technology-map.md)。

## 核心机制

先用照片与任务指令定位对象及交互部件，再从有机制的铰接资产库中取得候选，围绕部件、关节和运动证据排序，适配尺寸/外观并保留机构；最后验证导出和仿真运行。逐图生成网格与复用已有资产是两条路线，后者并未凭像素反演真实物理参数。

```mermaid
flowchart LR
  A["照片与任务指令"] --> B["定位对象和操作部件"]
  B --> C["按结构检索候选"]
  C --> D["适配外观与尺寸并保留机构"]
  D --> E["导出并执行物理门测试"]
  E --> F["构造仿真任务"]
```

## 源码运行时序图

固定提交 [ffd80501](https://github.com/AffordCraft/AffordCraft/tree/ffd805011204e935ab167493f1a5ae08eec2c381) 的 `scripts/run_pipeline.py` 负责批次编排。未执行上游脚本。

```mermaid
sequenceDiagram
  participant C as run_pipeline.py
  participant P as CoACD 与物理服务
  participant B as RuntimeBackend
  participant M as BudgetedConstruction
  C->>P: 先运行 CoACD 健康检查
  C->>P: 实例化 PhysicsServices
  C->>B: 按单物体或场景模式初始化
  C->>M: 注入后端与冻结构建策略
  loop 每个未处理输入
    C->>M: run(case)
    M-->>C: 返回该输入的构建结果
    C->>C: 写入每输入 JSONL、独立结果及进度
  end
```

## 实验与评测

表 1 的完整照片协议使用 31 类 2,000 张图，需给定对象类别的任务指令但不给框/掩码；1,713/2,000 通过物理门。200 张人工标注子集上，62.5% 任务正确、53.5% 任务就绪。50 张杂乱图的 237 个已标对象中 162 个过门；按对象评估，不算场景重建。实机七个物体，原方案 15/21、经缩放 18/21；是从资产推导的动作验证而非通用训练策略成功率。

## 与其他工作对比

- 横向索引见 [失败导向采集与可组合世界动作模型：具身智能小站 10-13 期 34 篇阅读坐标](../overview/embodied-station-2026-10-13-34-papers-technology-map.md)；同 arXiv 不重复造页。

## 结论

复用机构减少逐物重建成本，但物理有效和任务就绪必须分别验收。

- 固定输入集合与资产库，对比 85.65% 物理门与 53.5% 人工子集任务就绪。
- 缩放后的实机动作验证单列，不拿来代替合成场景策略评测。
- 优先复跑公开记录的评分统计，再评估本地生成与资产适配。

## 工程实践

固定资产库版本，保留机械结构、候选顺序、失败原因和相同物理门。附录 A.9 的每输入耗时与按通过样本估算的 GPU 分钟不同；物理门通过之后还须单独检查部件与运动能否完成给定任务。

## 局限与风险

类别由指令给定，因此类别覆盖不等于开放词汇识别；人工任务就绪判断只有 200 个输入。候选机制受库覆盖限制；逐物评估未量化复杂场景的尺度、支撑和布局一致性。

## 关联页面

- [crisp-real2sim](../methods/crisp-real2sim.md)
- [simulation-evaluation-infrastructure](../concepts/simulation-evaluation-infrastructure.md)
- [robot-simulation-three-layers](../concepts/robot-simulation-three-layers.md)
- [embodied-station-2026-10-13-34-papers-technology-map](../overview/embodied-station-2026-10-13-34-papers-technology-map.md)
- [Robot Simulation Scene Generation · 机器人仿真场景生成](../methods/robot-simulation-scene-generation.md)：对接将检索与外观适配后的可交互资产纳入可执行仿真场景的生成流程。

## 参考来源

- [affordcraft_task_ready_simulation_assets_arxiv_2610_06643.md](../../sources/papers/affordcraft_task_ready_simulation_assets_arxiv_2610_06643.md)
- [wechat_embodied_station_34_papers_mulligan_2026-10-13.md](../../sources/blogs/wechat_embodied_station_34_papers_mulligan_2026-10-13.md)
- [arXiv:2610.06643](https://arxiv.org/abs/2610.06643)

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2610.06643)
- [项目页](https://affordcraft.github.io)
- [https://github.com/AffordCraft/AffordCraft](https://github.com/AffordCraft/AffordCraft)
