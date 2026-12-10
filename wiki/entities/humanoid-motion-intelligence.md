---
type: entity
tags: [repo, curated-list, humanoid, motion-control, locomotion, loco-manipulation, vla, sim2real, survey, career, dataset, embodied-ai-lab]
topic: [ecosystem]
status: complete
updated: 2026-09-23
related:
  - ../overview/humanoid-motion-control-30-papers-technology-map.md
  - ../overview/humanoid-rl-motion-control-body-system-stack.md
  - ../overview/humanoid-motion-cerebellum-technology-map.md
  - ../overview/humanoid-amp-motion-prior-survey.md
  - ../overview/humanoid-loco-manip-161-papers-technology-map.md
  - ../overview/china-domestic-embodied-opensource-76-companies-technology-map.md
  - ../queries/open-source-motion-control-projects.md
  - ../queries/china-domestic-opensource-424-coverage.md
  - ../queries/hmi-opensource-projects-coverage.md
  - ../queries/hmi-papers-coverage.md
  - ../queries/humanoid-motion-tracking-method-selection.md
  - ../tasks/loco-manipulation.md
  - ../tasks/humanoid-locomotion.md
  - ../concepts/motion-retargeting.md
  - ../concepts/robot-simulation-three-layers.md
  - ../concepts/sim2real.md
  - ../methods/vla.md
  - ../entities/awesome-text-to-motion-zilize.md
  - ./robot-descriptions-py.md
  - ./embodied-industry-db.md
  - ../../roadmap/motion-control.md
sources:
  - ../../sources/repos/humanoid-motion-intelligence.md
  - ../../sources/blogs/wechat_realxiaoze_robot_simulation_stack_2026-09-20.md
  - ../../sources/blogs/wechat_embodied_ai_lab_30_papers_humanoid_motion_control_2026-09-18.md
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_rl_motion_survey.md
  - ../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_motion_cerebellum_survey.md
  - ../../sources/repos/robot-descriptions-py.md
original:
  - ../../sources/repos/humanoid_motion_intelligence_readme_reading_hmi3.md
summary: "具身智能研究室维护的人形运动智能 GitHub 知识库：六条技术路线 + 191 篇论文解读 + 586 个开源项目主表 + 40 个数据集 + 176 家公司主表；与站内收录的微信策展同源，作外部总入口而非镜像。"
---

# Humanoid Motion Intelligence（人形机器人运动智能知识库）

**Humanoid Motion Intelligence**（GitHub：[`RealXiaoze/humanoid-motion-intelligence`](https://github.com/RealXiaoze/humanoid-motion-intelligence)）是 **具身智能研究室** 出品的开源 Markdown 知识库：把人形 **运动智能** 从动作数据到实机部署放进同一张问题地图，并挂上论文解读、开源入口、数据集、产业信号与求职材料。

| 字段 | 内容 |
|------|------|
| 机构 | 具身智能研究室（Embodied AI Lab） |
| 仓库 | <https://github.com/RealXiaoze/humanoid-motion-intelligence> |
| 许可 | 原创编排 CC BY-NC-SA 4.0；校验脚本 MIT |
| 规模（2026-09-10） | 191 篇论文 · 586 个开源项目 · 40 个数据集 · 176 家公司；515 ★ |
| 定位 | 策展知识库（非算法训练仓） |

## 一句话定义

面向人形运动智能的 **结构化外部策展仓**（六条研发路线 + 论文/开源/数据集三索引），与站内已收录的公众号长文同源，适合当持续更新入口，而不是再抄一遍列表。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| AMP | Adversarial Motion Prior | 用对抗判别约束策略接近人类运动分布 |
| LocoManip | Loco-Manipulation | 移动与操作在同一闭环中改变场景状态 |
| VLA | Vision-Language-Action | 视觉–语言–动作统一策略，常作上层调用 |
| WBC | Whole-Body Control | 全身多任务 / 多接触控制框架 |
| Sim2Real | Simulation to Real | 仿真策略迁移到真机的工程主线 |
| MoCap | Motion Capture | 动捕数据，常作重定向与模仿学习上游 |
| BFM | Behavior Foundation Model | 身体级行为基座，封装可提示低层技能 |
| WAM | World-Action Model | 联合预测未来视觉与可执行动作的上层模型 |

## 为什么重要

- **把微信长文落成可克隆仓库**：站内已收录大量「具身智能研究室」综述（[42 篇身体系统栈](../overview/humanoid-rl-motion-control-body-system-stack.md)、[64 篇运动小脑](../overview/humanoid-motion-cerebellum-technology-map.md)、[30 篇运动控制六线](../overview/humanoid-motion-control-30-papers-technology-map.md) 等）；该仓是同一策展逻辑的 **GitHub 主站**，便于 Agent 全目录检索与人类对照更新。
- **按最终解决的问题分类**：AMP / Mimic / Diffusion / Transformer 只作方法标签；主轴是「数据 → 身体能力 → 物理交互 → 上层调用 → 部署」。
- **开源、数据与产业旁路齐全**：论文表标注开源程度；另有数据集 `Dxxx`、按公司拆开的官方开源、招聘快照——使用前必须回一手来源核时效。
- **规模在扩，不要整仓镜像**：2026-07 收录时约 145 篇 / 166 项；2026-09 复核已到 **191 / 586**。站内只做交叉引用与导读，不复制上游表格。

## 核心结构

### 六条技术路线（问题地图）

```mermaid
flowchart TB
  A["视频 / MoCap / 遥操作"] --> B["动作数据与重定向"]
  B --> C["Locomotion 与运动先验"]
  B --> D["动作跟踪与全身控制"]
  C --> E["LocoManip"]
  D --> E
  E --> F["世界模型 / VLA / Agent"]
  F --> G["真实机器人"]
  G --> H["失败日志回流"]
  H -.-> B
  I["工程与实机部署"] -.-> B
  I -.-> C
  I -.-> D
  I -.-> E
  I -.-> F
  I -.-> G
  J["数据集 Dxxx"] -.-> B
  J -.-> F
```

上游 README 强调：六条路线是 **资料分类**，不等于六个并列研究方向。核心是两条运动基座主线——**自主运动**（速度/地形/行为提示）与 **参考跟踪**（动作/关键点/人体信号）；数据在上游，LocoManip 与 VLA/WAM/Agent 在下游，工程层横向支撑。

| 路线 | 上游自报规模 | 主要回答的问题 | 本库邻近页 |
|------|-------------|----------------|------------|
| 动作数据与重定向 | 17 篇 / 47 项 | 人体/视频如何变成可训练机器人参考 | [Motion Retargeting](../concepts/motion-retargeting.md) |
| Locomotion 与运动先验 | 39 篇 / 61 项 | 基础移动、地形、行为先验如何形成 | [humanoid-locomotion](../tasks/humanoid-locomotion.md)、[AMP 综述](../overview/humanoid-amp-motion-prior-survey.md) |
| 动作跟踪与全身控制 | 40 篇 / 52 项 | 参考如何稳定执行并处理失配/恢复 | [运动跟踪选型](../queries/humanoid-motion-tracking-method-selection.md) |
| LocoManip | 31 篇 / 37 项 | 移动–接触–操作如何改变场景 | [loco-manipulation](../tasks/loco-manipulation.md)、[161 篇地图](../overview/humanoid-loco-manip-161-papers-technology-map.md) |
| 世界模型、VLA 与 Agent | 47 篇 / 103 项 | 预测、生成与技能调度 | [VLA](../methods/vla.md) |
| 工程与实机部署 | 17 篇 / 286 项 | 接口、仿真、安全与 Sim2Real | [Sim2Real](../concepts/sim2real.md)、[运动控制主路线](../../roadmap/motion-control.md) |

工程层项目数（286）远高于其他路线，是因为 URDF/SDK、仿真器、控制库、数据工具和部署中间件都汇在这里——**条目数 ≠ 方法贡献**。

### 导航入口（仓库 README，2026-09-10）

| 想解决什么 | 上游入口 |
|------------|----------|
| 建立完整技术路线 / 新手路径 | [`技术路线/README.md`](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E6%8A%80%E6%9C%AF%E8%B7%AF%E7%BA%BF/README.md) |
| 查论文与稳定 ID（Pxxx） | [`论文与项目/README.md`](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/README.md)（**191** 条）→ 站内导航见 [HMI 论文总索引 · 阅读导航](../queries/hmi-papers-coverage.md) |
| 找代码与复现入口 | [开源项目主表](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E5%BC%80%E6%BA%90%E9%A1%B9%E7%9B%AE%E4%B8%BB%E8%A1%A8.md)（**586** 项）→ 站内导航见 [HMI 开源项目主表 · 阅读导航](../queries/hmi-opensource-projects-coverage.md) |
| 按公司查官方开源 | [`具身智能公司的开源项目/`](https://github.com/RealXiaoze/humanoid-motion-intelligence/tree/main/%E5%85%B7%E8%BA%AB%E6%99%BA%E8%83%BD%E5%85%AC%E5%8F%B8%E7%9A%84%E5%BC%80%E6%BA%90%E9%A1%B9%E7%9B%AE)（约 81 家页面；只收可核验归属） |
| 查训练数据 | [`数据集/README.md`](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E6%95%B0%E6%8D%AE%E9%9B%86/README.md)（40 个 `Dxxx`） |
| 国内机构开源全景（76 家 · 424 项） | [微信全景 2026-09-06](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md) → [五层技术地图](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md) + [424 项覆盖索引](../queries/china-domestic-opensource-424-coverage.md) |
| 产业信号 / 求职面经 | [`公司与产业/`](https://github.com/RealXiaoze/humanoid-motion-intelligence/tree/main/%E5%85%AC%E5%8F%B8%E4%B8%8E%E4%BA%A7%E4%B8%9A)（176 家）、[`求职与岗位/`](https://github.com/RealXiaoze/humanoid-motion-intelligence/tree/main/%E6%B1%82%E8%81%8C%E4%B8%8E%E5%B2%97%E4%BD%8D) |
| RL 工具分层选型 | [`强化学习开发者必备开源资料/`](https://github.com/RealXiaoze/humanoid-motion-intelligence/tree/main/%E5%BC%BA%E5%8C%96%E5%AD%A6%E4%B9%A0%E5%BC%80%E5%8F%91%E8%80%85%E5%BF%85%E5%A4%87%E5%BC%80%E6%BA%90%E8%B5%84%E6%96%99/README.md) |

## 核心机制

上游 README 的组织方式（2026-11 通读 main 分支根 README）：先给 10 个资料入口，再按「研究问题」而非算法标签组织技术路线，每条路线配「核心思路 + 代表项目」。

| 层次 | README 做法 |
|------|-------------|
| 资料导航 | 论文解读、技术与研究、数据集、公司主表、公司开源、仿真训练工具、工程部署、书籍课程、求职、全部目录共 10 个入口 |
| 研究方向 | 当前 README 为 **五大方向**：动作数据与跨本体迁移、运动控制与全身行为、物体交互与全身操作、世界模型与通用动作策略、任务规划与长程自主执行（各 4–6 条路线） |
| 横向主题 | 感知与状态估计、适应与持续改进、Sim2Real、安全与评测不单列方向，集中收在「工程与实机部署」 |
| 使用方式 | 可克隆后交给能读文件的 Agent 检索，结合自身本体与实验条件提问；引用约定见上游 AGENTS.md |

**口径差异（推断）：** 本页上文的「六条路线 · 191 篇」是 2026-09-10 的快照；2026-11 的 README 已重组为五大方向，且论文编号已到 P5xx。引用具体数字前以上游最新 README 为准。

## 工程实践

| 场景 | 建议用法 |
|------|----------|
| Agent 辅助学习路线 | 克隆仓库后让 Agent 先读根 README、`AGENTS.md` 与 `技术路线/`，再按背景给分阶段验收标准 |
| 算法改进 brainstorm | 描述本体/观测/奖励/训练现象，要求对照相邻 `Pxxx` 设计可消融改进，而非只列算法名 |
| 开源选型 | 先查开源主表的「定位」与开源标注，再跳官方仓核对许可证与真机入口；公司官方仓另走「按公司拆页」目录 |
| 数据选型 | 先分清原始数据集 / 训练配方 / rollout 日志 / 仿真资产（见上游数据集 README），再打开数据卡核对许可与本体依赖 |
| 求职准备 | 面经与招聘快照仅作线索；投递前回公司招聘页确认 |

**开源状态（本仓自身，2026-09-10）：** 知识库内容 **已公开**；分层许可见上游 [`LICENSE.md`](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/LICENSE.md)。**无可运行训练入口**（不是算法实现仓）；复现走各论文官方代码链接。

## 源码运行时序图

**不适用**。经核查 [`RealXiaoze/humanoid-motion-intelligence`](https://github.com/RealXiaoze/humanoid-motion-intelligence)（快照 [`ab443e52`](https://github.com/RealXiaoze/humanoid-motion-intelligence/tree/ab443e52531dd3cab3cb884407d55c2ea514402e)，共 916 个文件），仓库内容为结构化 Markdown 知识库、论文逐篇解读与主表索引，仅包含 1 个仓库结构校验脚本 `.github/scripts/validate_public_tree.py`，不提供可运行的机器人算法训练或部署程序；各论文及工程栈的运行时序见对应官方实体页。

## 局限与风险

- **第三方策展，非一手论文**：数值、消融与开源声明以 arXiv / 项目页为准。
- **与本库分工**：[`Robotics_Notebooks`](https://github.com/ImChong/Robotics_Notebooks) 做跨主题编译与图谱；该仓做同主题的路线+产业+求职聚合——**勿整仓镜像**，只交叉引用。结构化产业时间线与受控技术轴收敛见互补库 [具身产业库](./embodied-industry-db.md)（CC BY 4.0；**不得导入本 HMI 表格**，只作线索回到一手来源）。
- **导读页是快照**：论文导读覆盖 P001–P191 的挂接（少数待补）；开源主表导读仍以 2026-07 的 166 项为深读快照，上游 586 项以原文为准。
- **招聘与公司信息不构成排名或投资建议**；上游也明确声明产品发布 ≠ 独立验证能力。
- **许可边界**：原创解读 CC BY-NC-SA 4.0；转载需署名且非商业；论文图与上游代码许可证不变。

## 关联页面

- [人形 RL 身体系统栈](../overview/humanoid-rl-motion-control-body-system-stack.md) — 同公众号 42 篇八层管线视角
- [运动小脑 64 篇技术地图](../overview/humanoid-motion-cerebellum-technology-map.md) — 动作小脑横切面
- [AMP 运动先验综述](../overview/humanoid-amp-motion-prior-survey.md) — 运动先验姊妹篇
- [人形 Loco-Manip 161 篇技术地图](../overview/humanoid-loco-manip-161-papers-technology-map.md) — 移动操作全谱
- [HMI 论文总索引 · 阅读导航](../queries/hmi-papers-coverage.md) — 总索引接到本库详情页（P146–P191 为本次增量挂接）
- [HMI 开源项目主表 · 阅读导航](../queries/hmi-opensource-projects-coverage.md) — 166 项快照导读；上游现 586 项
- [国内具身开源全景（76 家 · 424 项）](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md) — 2026-09-06 公众号五层机构清单
- [424 项覆盖索引](../queries/china-domestic-opensource-424-coverage.md) — 424 项逐条可点开的阅读导航
- [开源运动控制项目结构化摘要](../queries/open-source-motion-control-projects.md) — 本库另一条开源项目方法地图
- [人形运动跟踪方法选型](../queries/humanoid-motion-tracking-method-selection.md)
- [运动控制主路线](../../roadmap/motion-control.md)
- [Awesome Text-to-Motion（Zilize）](./awesome-text-to-motion-zilize.md) — 人体 T2M 清单对照（非机器人控制）
- [robot_descriptions.py](./robot-descriptions-py.md) — 主表「工程与实机部署」条目的独立详情；选型见 [机器人描述目录](../comparisons/robot-description-catalogs.md)
- [具身产业库（Embodied Industry DB）](./embodied-industry-db.md) — 事件 YAML + 轴收敛 + 商业信号；技术定义链回本库 wiki

## 参考来源

- [sources/repos/humanoid-motion-intelligence.md](../../sources/repos/humanoid-motion-intelligence.md)
- [sources/repos/robot-descriptions-py.md](../../sources/repos/robot-descriptions-py.md) — 主表工程条目加深
- [微信 · 42 篇 RL 运动控制](../../sources/blogs/wechat_embodied_ai_lab_humanoid_rl_motion_survey.md)
- [微信 · 运动小脑 64 篇](../../sources/blogs/wechat_embodied_ai_lab_humanoid_motion_cerebellum_survey.md)
- [微信 · 国内开源全景 76 家 424 项](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)

## 推荐继续阅读

- [GitHub 仓库 README（入口与六条路线）](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/README.md)
- [技术路线总览与新手学习路径](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E6%8A%80%E6%9C%AF%E8%B7%AF%E7%BA%BF/README.md)
- [数据集主表（D001–D040）](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E6%95%B0%E6%8D%AE%E9%9B%86/%E6%95%B0%E6%8D%AE%E9%9B%86%E4%B8%BB%E8%A1%A8.md)
- [许可与版权边界](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/LICENSE.md)
- [awesome-humanoid-robot-learning](https://github.com/YanjieZe/awesome-humanoid-robot-learning)（互补论文列表）
