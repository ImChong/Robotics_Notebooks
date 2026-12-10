---
type: entity
tags: [paper, teleoperation, manipulation, surgical-robotics, healthcare, humanoid, nature, ucsd]
status: complete
updated: 2026-12-10
venue: "Nature 2026"
summary: "UCSD（Liang/Yip 等，Nature 2026）：首次 in vivo 系统评估人形机器人腹腔镜手术——通用器械遥操作框架经台架/干实验室/活体猪验证，完成腹腔镜胆囊切除术，精度可比专用平台但标定与时长仍是临床前瓶颈。"
original: ../../sources/papers/humanoid_surgeon_nature_2026.md
sources:
  - ../../sources/papers/humanoid_surgeon_nature_2026.md
related:
  - ../tasks/teleoperation.md
  - ../tasks/manipulation.md
  - ../entities/paper-notebook-lapsurgie-humanoid-robots-performing-surgery-via.md
  - ../entities/paper-notebook-humanoids-in-hospitals-a-technical-study-of-huma.md
  - ../overview/paper-notebook-category-07-teleoperation.md
doi: 10.1038/s41586-026-10796-x
---

# Humanoid Surgeon（In Vivo Laparoscopic Feasibility）

**Humanoid Surgeon**（*In vivo feasibility study of humanoid robots in surgery*，Zekai Liang / Michael Yip 等，**UCSD ARCLAB × 外科**，**Nature 2026**，[DOI:10.1038/s41586-026-10796-x](https://doi.org/10.1038/s41586-026-10796-x)，[项目页](https://humanoid-surgeon.github.io/)）对 **当代通用人形机器人** 能否承担 **微创手术（MIS）** 给出首个 **活体（in vivo）** 证据链：在延续 [LapSurgie](https://arxiv.org/abs/2510.03529) 的 **inverse-mapping + RCM** 腹腔镜遥操作框架上，用 **off-the-shelf 器械** 完成 **猪模型腹腔镜胆囊切除术**，并与 **da Vinci 类专用平台** 对照讨论临床就绪度。

## 一句话定义

**用轻量可移动的人形机器人（Surgie）在现有手术室工作流中遥操作通用腹腔镜器械，经台架→干实验室→活体猪三级评测证明腹腔镜胆囊切除的可行性，同时暴露标定频率与手术时长等距临床部署仍远的工程瓶颈。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| MIS | Minimally Invasive Surgery | 微创手术；本文聚焦腹腔镜路径 |
| RCM | Remote Center of Motion | 远程运动中心约束；器械支点固定在腹壁戳卡 |
| OR | Operating Room | 手术室；人形优势之一是可融入既有 OR 布局 |
| Teleop | Teleoperation | 外科医生在控制台远程驱动人形执刀 |
| da Vinci | da Vinci Surgical System | Intuitive 专用多臂手术机器人对照基准 |
| Cholex | Cholecystectomy | 胆囊切除术；本文 in vivo 主任务 |

## 为什么重要

- **证据层级跃迁：** 从 [LapSurgie](../entities/paper-notebook-lapsurgie-humanoid-robots-performing-surgery-via.md) 的用户研究与台架验证，推进到 **Nature 级 in vivo 猪模型完整手术**——回答「通用人形离真实手术还有多远」这一此前缺位的实证问题。
- **部署叙事不同于专用手术机器人：** Surgie 约 **5 ft / 60 lb**（新闻稿），相对 **~1800 lb、需改造 OR** 的专用系统，更契合 **偏远/资源不足/野战医疗** 等「难以添置专用手术岛」的场景（见 UCSD 新闻稿与 [Humanoids in Hospitals](../entities/paper-notebook-humanoids-in-hospitals-a-technical-study-of-huma.md) 姊妹路线）。
- **通用人形 vs 专用平台权衡：** 同一硬件可覆盖 **手术辅助、器械递送、术后清理** 等全身任务，而非单一功能的手术臂；代价是当前 **标定与时长** 仍显著弱于成熟商用手术机器人。
- **临床–工程联合范式：** UCSD **Center for the Future of Surgery** 与 ARCLAB 合署验证，体现 MIS 评测必须 **外科主导 + 机器人栈落地** 的双轨迭代。

## 流程总览

```mermaid
flowchart TB
  subgraph framework [人形腹腔镜遥操作框架]
    console["外科控制台<br/>立体视觉 + 手柄指令"]
    mapping["Inverse-mapping<br/>RCM 约束"]
    humanoid["Surgie 人形平台<br/>~5 ft / 60 lb"]
    tools["Off-the-shelf<br/>腹腔镜器械 + 适配器"]
    console --> mapping --> humanoid --> tools
  end
  subgraph eval [三级评测管线]
    bench["台架表征<br/>工作空间 / 指令跟踪"]
    drylab["干实验室用户研究<br/>多手术经验层级"]
    invivo["活体猪 in vivo<br/>腹腔镜胆囊切除术"]
    bench --> drylab --> invivo
  end
  subgraph teams [活体实验编队]
    hr["主体人机团队<br/>Surgie + 人类助手"]
    rr["第二台 Surgie<br/>病例1短时持镜/牵拉"]
  end
  framework --> eval
  invivo --> hr
  invivo --> rr
  subgraph baseline [对照语境]
    dvr["专用平台<br/>da Vinci 等"]
  end
  eval -.->|"精度可比；时长/标定差距"| baseline
```

## 核心机制（归纳）

### 1）遥操作与器械接口

- **控制链：** 外科医生在控制台操作 → 立体视觉实时反馈 → 人形双臂执持 **标准腹腔镜器械**（经适配器）。
- **运动学：** 延续 LapSurgie 的 **inverse-mapping**，对手持 **manual-wristed** 器械维持 **RCM**，使腹壁戳卡处支点稳定。
- **与专用机器人差异：** 无需整机专用器械生态，但依赖人形 **双臂协调 + 适配器** 在狭窄术野内复现专用多臂布局。

### 2）Surgie 平台与术式

- **平台：** 团队昵称 **Surgie** 的 UCSD 人形；轻量、可移动，可站在常规 OR 内（新闻稿：与现有工作流融合度超预期）。
- **In vivo 任务：** **腹腔镜胆囊切除术** — 布署、戳卡、牵拉、分离、夹闭、肝床摘除（项目页 Fig. 4–5）。
- **编队：**
  - **人机：** 一台 Surgie 由资深外科医生在控制台遥操作，床旁主要由人类助手辅助；
  - **第二台人形：** 仅在第一例短时参与持镜与牵拉；两例主要床旁辅助仍由人类提供。不能理解为双人形独立完成整个术式。

### 3）分层评测设计

| 阶段 | 目的 | 要点 |
|------|------|------|
| Benchtop | 技术可行性 | 手术工作空间覆盖、**command-execution tracking**（Fig. 2） |
| Dry-lab | 人因与临床就绪度 | 不同手术经验操作员；相对专用平台的任务表现 |
| In vivo porcine | 活体安全与完整术式 | 完整 MIS 流程；世界首次报道级 **人形 in vivo 手术** 可行性（UCSD 新闻稿） |

### 4）相对 da Vinci 类平台的结论与缺口

- **精度：** 共同作者 Shanglei Liu 称遥操作人形精度 **可与专用手术机器人系统相当**（UCSD 新闻稿）。
- **时长：** 明显长于成熟专用系统；类比早期 robotic cholecystectomy **~6 h → ~30 min** 的商用演进，团队认为随迭代可改善。
- **标定：** 术中需 **多次重新标定** — 当前主要工程痛点之一。
- **远程：** **Latency** 仍是向偏远社区 **远程手术** 扩展前需优化的维度。

## 工程实践

本页为论文策展归纳：工程落地请按本页「流程总览」「核心机制」与「参考来源」中的原文核对设置。作者在论文 §6.3 公布 [Zenodo 代码](https://zenodo.org/records/18023650)；本次仅核对其公开文件目录，未审查实际运行入口或复现，因此不编造未经源码核对的运行时序图。

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 评测与结果

| 阶段 | 设置要点 | 主要结论 |
|------|----------|----------|
| 台架 | 工作空间 + command-execution tracking | 量化人形术野可达性与指令跟踪误差（Fig. 2） |
| 干实验室 | 多手术经验层级操作员 | 相对专用平台评估任务表现与临床就绪度 |
| In vivo 猪 | 2 例腹腔镜胆囊切除术 | 两例均完成、无需转传统/开放术；**夹闭和结扎由人工腹腔镜完成**，第二人形只在病例 1 短时协助（Fig. 4） |
| 对照 | da Vinci 类专用平台 | 精度可比；**时长与标定频率**显著落后成熟商用系统 |

## 对比

| 平台或评估阶段 | 关键特征 | 结论边界 |
|---|---|---|
| da Vinci 等专用手术机器人 | 专门为微创操作设计的器械和操作机构 | 是成熟专用系统的性能参照，不能仅以机器人形态比较安全性 |
| 通用人形腹腔镜遥操作 | 人形平台操纵常规器械，适配既有手术室工作流 | 论文评估台架、干实验室与活体猪模型中的可行性 |
| 临床人体手术 | 涉及临床有效性、监管审批及长期安全性 | 活体动物实验成功不等于已证明人体临床安全或可替代外科医生 |

论文的比较主要是可行性和系统特性：O-ring 测试中人形与 dVRK 的加权错误相近（4.53 ± 3.14 对 4.59 ± 2.53），但人形耗时更长（74.67 ± 39.22 s 对 43.01 ± 15.25 s）；FLS peg transfer 中人形的平衡得分为 85.39 ± 16.25，低于 da Vinci Xi 的 97.67 ± 1.54。不能将活体猪实验外推为临床就绪。详见 [作者公开全文](https://arxiv.org/html/2607.07972) Tables 1–2 和 [通读核对记录](../../sources/papers/humanoid_surgeon_nature_2026.md)。

## 结论

**这篇工作的贡献不是「更巧的手」，而是把「通用人形能否承担微创手术」从台架与用户研究推进到活体证据这一级；代价是标定负担与手术时长仍与成熟专用平台差着工程代际。**

- 起作用的机制是延续 LapSurgie 的 **inverse-mapping + RCM**：人形双臂经适配器持标准腹腔镜器械、腹壁戳卡支点保持稳定，因而不必自带专用器械生态。
- 证据强度来自 **三级评测链**（台架 command-execution tracking → 多经验层级干实验室 → 活体猪完整胆囊切除），而不是单次演示；in vivo 阶段还给出人机与机机两种编队。
- 适用边界是 **偏远/资源不足/野战医疗** 这类难以添置专用手术岛的场景：卖点是 ~5 ft / 60 lb 的部署弹性与手术辅助、器械递送、术后清理等全身任务扩展。
- 主要缺口明确：术中需 **多次重新标定**、时长明显长于成熟专用系统、远程手术还卡在 latency。
- 定位仍是 **preclinical feasibility**：作者所称的「精度可比」限于遥操作精度，不含吞吐量、无菌流程与器械生态；代码已通过论文所列 Zenodo 归档发布，但未做本地复现。

## 核心信息

| 字段 | 内容 |
|------|------|
| 机构 | 加州大学圣地亚哥分校（UCSD）— Jacobs School of Engineering（ARCLAB / ECE）+ Department of Surgery |
| 平台 | Surgie 人形（~5 ft，~60 lb） |
| 术式 | 腹腔镜胆囊切除术（活体猪） |
| 发表 | Nature，2026-07-08 在线 |
| 代码 | 作者公开 [Zenodo 代码归档](https://zenodo.org/records/18023650)（`g1_teleoperate-lap_surgie.zip`）；项目页仍无 GitHub 直链，暂未核实运行入口 |

## 常见误区与局限

1. **in vivo 猪模型 = 临床已可用：** 本文为 **preclinical feasibility**；监管、长期安全性、大规模 RCT 均未覆盖。
2. **精度相当 = 全面替代 da Vinci：** 作者强调的是 **teleoperated precision** 可比，而非 **吞吐量、标定负担、无菌流程、器械生态** 已等价。
3. **人形优势在「更巧的手」：** 核心叙事是 **部署弹性 + 全身任务扩展**（移动、递器械、清理 OR），而非单指灵巧度已超专用手术臂。
4. **LapSurgie 与本文重复：** [LapSurgie](../entities/paper-notebook-lapsurgie-humanoid-robots-performing-surgery-via.md) 是框架与用户研究前序；**Nature 2026** 是同一技术线的 **活体系统评估升格**。

## 关联页面

- **前序框架：** [LapSurgie（Paper Notebooks 待深读）](../entities/paper-notebook-lapsurgie-humanoid-robots-performing-surgery-via.md) — inverse-mapping + RCM 手持腹腔镜（arXiv:2510.03529）
- **医院通用人形：** [Humanoids in Hospitals（计划实体）](../entities/paper-notebook-humanoids-in-hospitals-a-technical-study-of-huma.md) — 同一 UCSD 线医院场景替代体研究
- **任务层：** [Teleoperation](../tasks/teleoperation.md) — 手术遥操作与专用/通用人形对照；[Manipulation](../tasks/manipulation.md) — 器械级精细操作
- **分类索引：** [Paper Notebooks · Teleoperation](../overview/paper-notebook-category-07-teleoperation.md)

## 参考来源

- [humanoid_surgeon_nature_2026.md](../../sources/papers/humanoid_surgeon_nature_2026.md)
- 项目页：<https://humanoid-surgeon.github.io/>
- 期刊论文：<https://doi.org/10.1038/s41586-026-10796-x>
- 作者公开全文：<https://arxiv.org/html/2607.07972>（2607.07972v1）
- 作者公开代码归档：<https://zenodo.org/records/18023650>
- UCSD 新闻：<https://today.ucsd.edu/story/surgeons-use-teleoperated-humanoid-robots-to-perform-live-surgery-a-world-first>

## 推荐继续阅读

- [机器人论文阅读笔记：LapSurgie](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/07_Teleoperation/LapSurgie__Humanoid_Robots_Performing_Surgery_via_Teleoperated_Handheld_Laparoscopy/LapSurgie__Humanoid_Robots_Performing_Surgery_via_Teleoperated_Handheld_Laparoscopy.html)
- [机器人论文阅读笔记：Humanoids in Hospitals](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/06_Manipulation/Humanoids_in_Hospitals__Humanoid_Surrogates_for_Dexterous_Medical_Interventions/Humanoids_in_Hospitals__Humanoid_Surrogates_for_Dexterous_Medical_Interventions.html)
- [LapSurgie arXiv:2510.03529](https://arxiv.org/abs/2510.03529) — 同团队腹腔镜人形遥操作框架前序
- [Humanoids in Hospitals arXiv:2503.12725](https://arxiv.org/abs/2503.12725) — 医院场景人形替代体技术路线
- [UCSD ARCLAB · Humanoid Robots for Medicine](https://ucsdarclab.com/projects/humanoid-robots-for-medicine/)
- [LapSurgie（wiki 计划实体）](../entities/paper-notebook-lapsurgie-humanoid-robots-performing-surgery-via.md)
