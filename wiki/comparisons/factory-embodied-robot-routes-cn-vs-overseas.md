---
type: comparison
tags: [humanoid, industrial-deployment, vla, wheeled-robot, biped, safety, standards, economics, data-flywheel, comparison]
status: complete
topic: [ecosystem, systems]
updated: 2026-12-31
original:
  - ../../sources/blogs/wechat_zanehub_factory_embodied_robot_routes_cn_vs_overseas_2026-12-30.md
sources:
  - ../../sources/blogs/wechat_zanehub_factory_embodied_robot_routes_cn_vs_overseas_2026-12-30.md
  - ../../sources/sites/agility-robotics.md
  - ../../sources/blogs/gemini_robotics_25_general_dexterity.md
  - ../../sources/sites/humanoid-gb-48317-48316-2026.md
related:
  - ../concepts/embodied-ai-commercial-moat-engineering-metrics.md
  - ./wheeled-vs-biped-humanoid-deployment.md
  - ./embodied-fde-deployment-business-models-2026.md
  - ../entities/figure-ai.md
  - ../entities/agility-robotics.md
  - ../entities/gemini-robotics.md
  - ../entities/boston-dynamics.md
  - ../concepts/humanoid-mass-production-engineering.md
  - ../concepts/humanoid-testing-workflow.md
  - ../../roadmap/depth-humanoid-hardware-design.md
summary: "把国内外具身智能机器人进厂的公开数据翻译到同一张工程表：拆解演示/实训/部署三层口径，对比验证语言、模型分层与数据获取（部署即采集 vs 采集再部署）、本体构型与续航、投资回收期与有效效率公式、以及 ISO 10218:2025 与国标 GB/T 48316–48317 边界，并基于 Figure/Agility/Boston Dynamics/DeepMind 一手资料校正转述细节。"
---

# 国内外具身智能机器人进厂技术路线与场景差异对照

## 一句话定义

国内外具身智能机器人“进厂”的差异，本质是**验证语言（产线 KPI vs 台数/订单/产能）、成本与客户结构（高时薪大客户绑定 vs 低 BOM 供应链与碎片化工业订单）和标准阶段（既有安全红线 vs 新国标测试框架）共同作用的结果**；工程评估应统一用“演示 / 实训 / 部署”三层口径与同一套有效作业效率指标对齐。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| KPI | Key Performance Indicator | 产线关键绩效指标（节拍、班次成功率、干预次数等） |
| MTBF / MTTR | Mean Time Between Failures / Mean Time To Repair | 平均无故障时间与平均修复时间，决定设备可用度 $A$ |
| PoC | Proof of Concept | 产线实训或概念验证，限定工位/时段/安全监护 |
| RaaS | Robots-as-a-Service | 按服务或产能付费的多年期商业协议 |
| VLA | Vision-Language-Action | 视觉—语言—动作端到端多模态策略模型 |
| MES | Manufacturing Execution System | 工厂制造执行系统，下发工单并接收任务状态反馈 |
| PLd / SIL 2 | Performance Level d / Safety Integrity Level 2 | ISO 10218:2025 对齐的功能安全最低等级基线 |

## 为什么重要

- **防止“统计口径错觉”**：把“交付 1,000 台”等同于“部署 1,000 个无人值守工位”，或把“单次 96% 排序 PoC”等同于“满足 84 s 节拍的零干预产线”，都会直接误导技术选型与投资判断。
- **连接模型路线与产线账本**：本页与[具身智能商业护城河与工程验收口径](../concepts/embodied-ai-commercial-moat-engineering-metrics.md)（单体尽调六层框架）、[轮式与双足部署选型](./wheeled-vs-biped-humanoid-deployment.md)（底盘物理约束）和[具身 FDE 商业模式](./embodied-fde-deployment-business-models-2026.md)（交付链分工）互补，专门补齐**中外工业落地横向对照**与**立项协议清单**。
- **区分一手事实与二手转述**：依据 Zane Hub #434 框架整理，同时回源核对 Figure AI、Agility Robotics、Boston Dynamics、Google DeepMind 官方发布与国标目录，标出未核实项与关键版本边界。

## 核心原理

### 1. 三层“进厂”分级与两条收敛趋势

```mermaid
flowchart LR
  subgraph STAGES["进厂三层口径"]
    D1["演示 (Demo)<br/>受控环境 · 允许剪辑/兜底"]
    D2["实训 (Pilot / PoC)<br/>真实产线 · 限时段/有监护"]
    D3["部署 (Deployment)<br/>纳入班次节拍 · 考核 MTBF 与单件成本"]
    D1 --> D2 --> D3
  end

  subgraph FORKS["中外工程分叉"]
    OV["海外标杆侧重<br/>产线 KPI · 双足 + 端到端/三层<br/>部署即采集 · 高结构化标准工位"]
    CN["国内厂商侧重<br/>订单/产能/交付 · 轮式先行 + 换电<br/>采集再部署 · 痛点单工序切入"]
  end

  CONV["共同收敛方向<br/>1. 模型 + 显式安全控制混合架构<br/>2. 上料/搬运 → 装配/排序<br/>3. 按班次/产能服务化计价<br/>4. 国际安全底线 + 国内测试标准分层"]

  OV --> CONV
  CN --> CONV
  CONV --> D3
```

### 2. 中外公开路径横向对照

| 维度 | 海外标杆公开路径 | 国内头部公开路径 | 关键工程取舍 |
|------|------------------|------------------|--------------|
| **验证语言** | 累计件数、运行小时、节拍、班次成功率与干预率 | 订单金额、年产能、出货/销量、单班设计吞吐 | 前者回答“能否在节拍里活下来”，后者回答“能否规模化复制制造” |
| **策略架构** | 偏重端到端 VLA 或分层“VLM 规划 + VLA 动作 + RL 全身控”，外加独立规则安全层 | 较多采用抓取/搬运/插接等可定位子技能分层，强调工位成功率与可调试性 | 概率策略换型快但需把 96% 换算为每班干预数；子技能可控但泛化受限 |
| **数据获取** | **部署即采集**：现场运行与遥操/RL/仿真形成持续数据管线 | **采集再部署**：专建大型数据训练场/数据工厂（如北京石景山、上海张江、小鹏广州基地） | 训练场可快速扩量，但核心风险在于能否构造与真实产线一致的扰动分布 |
| **本体构型** | 公开标杆多坚持双足（Figure 02/03、Digit、Atlas、Apollo 2），卖“免产线改造” | 率先签大单的工业场景中轮式双臂占比高（如智元远征 A2-W），双足与灵巧手同步推进 | 平整地面固定路径下轮式能耗与维护占优；共通道安全评估并不因轮式而简化 |
| **连续作业** | 试点多为单班 10 h 或人工轮换，聚焦长周期可靠性暴露（如 Figure 02 前臂改版） | 指向两/三班倒现实，强调自主换电（如优必选 Walker S2 热插拔） | 续航与换电把“班中停机”转化为“班间调度”，直接决定有效作业率 |
| **切入工位** | 高结构化、大批量标准工位（钣金上料、AMR 料箱搬运、零件排序） | “脏累险重复”痛点单工序（上料、配送、线束插拔） | 标准工位易量化 KPI；柔性线束等难工序一旦跑通经济性更强但标定成本高 |
| **客户与成本** | 汽车主机厂/大物流多年期大客户绑定，高时薪、强合规门槛 | 零部件/3C/制造业碎片化订单、短决策链、完整供应链压低 BOM | 海外卡在成本下降速度与单客户节奏，国内卡在现场可靠性与跨工位边际成本 |

### 3. 一手可核海外案例 vs 国内公开进展

| 案例 | 层级 | 已核实核心事实（来源口径） | 未披露 / 边界说明 |
|------|------|----------------------------|-------------------|
| **[Figure 02](../entities/figure-ai.md) · 宝马斯帕坦堡** | 部署（已退役归档） | 官方（2025-11-19）：11 个月、周一至周五 10 h 班次、**>90,000 件**钣金件、**>1,250 h**、参与 30,000+ 辆 X3、约 120 万步 / 200+ 英里；KPI 为 84 s 总循环 / 37 s 上料 / >99% 班次目标 / 零干预目标 / 2 s 内 5 mm 公差。**前臂**是最高硬件故障点（3 DoF 腕部热约束、分布 PCB、动态线缆），促成 Figure 03 直连架构改版 | 未公开完整遥操比例与实际达成干预率曲线 |
| **Figure 03 · 宝马 Hall 52** | 演示 / 早期试点 | 官方（2026-06-30）：首次在斯帕坦堡 Hall 52 演示物流排序（sequencing）并推拉重金属料车，由 Helix 02 驱动 | 官方仅定性称为“首次演示”，**未披露**运行时长、件数、成功率与干预率 |
| **[Agility Digit](../entities/agility-robotics.md) · GXO Flowery Branch** | 商用 RaaS 部署 | 官方（2025-11-20）：在 AMR 与输送线间累计搬运 **>100,000 个料箱**（2024-06 开启 RaaS 协议）；截至 2026-11 全车队累计 >65,000 h | 公开里程碑未拆分全部接管与运维人工分母 |
| **[Gemini Robotics 2.5](../entities/gemini-robotics.md) + Apollo 2 · 奔驰** | 实训 / PoC | 官方自报（2026-11-10）：匈牙利凯奇凯梅特与德国辛德芬根工厂 kitting POC 成功率 **96%**；200+ 任务相对基线成功率 +30%–100%、速度 +20%–30%；安全推理引导在障碍物/人员附近完成表现 +33% / +43% | 属 POC 与内部评测；未披露样本数、底层指令接口形式与生产 SLA |
| **[Boston Dynamics Atlas](../entities/boston-dynamics.md) · HMGMA** | 实训 / PoC | 官方（2026-12-16）：1 周 RMAC 端到端排序 PoC（10–20 件/批、20+ min 长程任务），**98%** 完成率、**9.5%** 干预率（约每 20 分钟 1 次自然语言提示，非遥操作）、**1–2 min/件**（约为量产节拍一半速度）；三层为 System 0（50 Hz RL WBC）/ System 1（5 Hz 统一动作模型，~400 h 后训练）/ System 2（~0.33 Hz 微调 Gemini ER 接入 MES JSON） | 官方目标 2027 量产准备、2028 工厂排序部署，当前速度尚需提升约 2× |
| **国内头部（优必选 / 智元 / 宇树 / 它石智航 / 小鹏 IRON）** | 商业交付 / 实训并存 | 公开财报/公告/媒体口径：优必选 2025 年营收 20.01 亿元、全尺寸具身人形销量 1,079 台（8.2 亿元，订单口径近 14 亿元），Walker S2 支持热插拔换电；智元×富临精工近百台远征 A2-W 合同；宇树 2025 营收 16.99 亿元、人形出货 >5,500 台（2026-03-20 IPO 获受理，**2026-08-19 已科创板上市 `688836`**）；它石智航与安波福（100 台计划）、天海电子（战略合作）布局线束装配；小鹏建约 5 万 m² 广州数据工厂 | 订单金额≠确认收入；规划部署数≠已验收工位；它石智航“70%–80% 人工效率”与智元“单班 1,000 箱”为公开媒体/作者口径，尚缺独立第三方现场审计 |

### 4. 投资回收期与有效作业效率模型

文章把采购决策抽象为回收期公式：

$$
T = \frac{C_{\text{本体}} + C_{\text{集成}} + C_{\text{维护}}}{N_{\text{班}} \cdot H_{\text{班}} \cdot \eta \cdot w_{\text{时薪}} - C_{\text{能耗}}},
\qquad
\eta = A \cdot (1 - s) \cdot \min\!\left(1,\, \frac{t_{\text{takt}}}{t_{\text{cycle}}}\right),
\qquad
A = \frac{\mathrm{MTBF}}{\mathrm{MTBF} + \mathrm{MTTR}}.
$$

- **量纲核对补充**：原公式未显式写出运行天数 $D$。若分子为总投资而分母用“日班次净节省”，结果单位是**天**；按年回收期核算时需乘年有效工作天数 $D$ 并确保维护与能耗同口径。同样，当机器人快于产线节拍（$t_{\text{cycle}} < t_{\text{takt}}$）时应截断在 1，避免高估实际产出。
- **失败率换算示例**：以 60 s 循环、10 h 班次（600 循环）计，**96% 成功率**（4% 失败率）意味着每 25 个循环出现 1 次异常，单班约 **24 次人工处理**。这解释了为何 96% 在 PoC 阶段亮眼，在零干预目标的车身节拍工位却难以验收。

### 5. 标准与安全合规：国际红线 vs 国内测试框架

| 标准 / 政策 | 时间与状态 | 核心边界 |
|-------------|------------|----------|
| **ISO 10218-1/-2:2025** | 2025-02 发布（第三版） | 并入 ISO/TS 15066 协作要求；引入 Class I/II 与 Annex C 必选安全功能；最低功能安全扩为 PLd/Cat 3，或 SIL 2/HFT=1（20 年），或 SIL 2/PFHd < 4.43×10⁻⁷；新增网络安全要求；**明确排除移动平台移动性危险**（需另结合 ISO 12100、ISO 13849、ISO 3691-4 / 制定中的 ISO/CD 25785-1 等论证） |
| **工信部《人形机器人创新发展指导意见》** | 2023-10-20 印发（2023-11 公开） | 明确 2025（创新体系初建、批量生产）与 2027（综合实力世界先进）双节点规划 |
| **GB/T 48317.1–5—2026 & GB/T 48316—2026** | 2026-09-28 发布 / 2027-04-01 实施 | 首批六项推荐性国标，覆盖总则/感知/决策/运控/作业及仿真测试平台技术规范；**本库尚未通读正式全文** |

## 工程实践

### 工厂导入技术协议六项核对清单

| 指标 | 定义 | 参考门槛（原文建议） | 对应风险 |
|------|------|----------------------|----------|
| 节拍 $t_{\text{cycle}}$ | 单循环时间，含夹具开合等待 | $\le$ 产线 $t_{\text{takt}}$ 的 90% | 产线降速、节拍不匹配 |
| 班次成功率 | 单班内无人工干预完成的循环比例 | $\ge 99\%$（搬运/上料） | 频繁人工介入 |
| 干预次数 | 每班人工复位、重抓、避让次数 | $\le 1$ 次/班 | 隐性人工成本 |
| 可用度 $A$ | $\mathrm{MTBF}/(\mathrm{MTBF}+\mathrm{MTTR})$ | $\ge 95\%$ | 停线损失 |
| 换型时间 | 从 A 件切换至 B 件的调试时间 | $\le 30$ min | 多品种小批量不适应 |
| 单件成本 | (折旧+维护+能耗+人工监护) ÷ 件 | $\le$ 现岗位人工成本 | ROI 不成立 |

### 验收测试三件套与合同边界

1. **耐久测试**：连续 72 小时或 8 个班次，逐次记录人工干预及其根因（区分感知、规划、抓取与硬件故障）。
2. **换型测试**：至少用两种来料状态验证切换时间与参数复用率。
3. **扰动恢复测试**：人为扰动来料位置、光照与表面状态，检查主动停机、安全退让与恢复流程。
4. **数据权属与停机边界**：涉及云端模型下发或远程遥操作接管时，须在合同阶段明确产线数据归属、远程接入权限与故障责任划分（对应 ISO 10218-1:2025 网络安全要求）。

## 局限与风险

- **主来源性质**：本页主框架编译自 Zane Hub #434（微信公众号个人观点文章，已剥离两处知识星球推广），无开源代码或实测数据集；文中“2026 Q1 融资 >300 亿元”“整机价 20–40 万元”“回收期 2–4 年”属二级口径/经验区间，未独立核实。
- **一手核查修正与澄清**：
  - 原文称“Figure 02 工位操作员从料架取出冲压件”，官方原文实指原人工工位职责（由 Figure 02 承接）。
  - Figure 03 Hall 52（2026-06-30）为官方定性的首次演示，不应与 Figure 02 的 1,250 h 产线数据混同为已量化部署。
  - 原文称 Gemini Robotics 2.5“直接输出关节指令”，但官方发布未披露底层动作接口形式与推理频率。
  - 原文写宇树“2026-03 提交 IPO 申请”，截至 2026-12 公开信息已更新为 `2026-08-19` 科创板挂牌上市（`688836`）。
  - 原文写工信部《指导意见》“2023-11 印发”，实际印发日为 2023-10-20（2023-11 对外公开发布）。
- **标准全文边界**：ISO 10218-1/-2:2025 与 GB/T 48316/48317 均仅核查公开目录/权威摘要，未读付费或正式全文；合规准入须以正式文本与认证机构评估为准。

## 关联页面

- [具身智能商业护城河与工程验收口径](../concepts/embodied-ai-commercial-moat-engineering-metrics.md) — 六层护城河尽调框架（姊妹页：Zane Hub #430）。
- 从任务规划、动作生成和底层控制的接口入手，定位工厂案例中的模型分工。[具身大模型分类学选型闭环](../overview/hub-embodied-foundation-model.md)
- [轮式与双足人形机器人部署选型](./wheeled-vs-biped-humanoid-deployment.md) — 静稳轮式 vs 双足物理与成本取舍（姊妹页：Zane Hub #411）。
- [具身机器人 FDE：部署能力、交付链与商业模式（2026）](./embodied-fde-deployment-business-models-2026.md) — 本体厂商、MaaS 与 RaaS 交付链对比。
- [人形机器人量产工程能力](../concepts/humanoid-mass-production-engineering.md) — FPY/RTY、Cpk/PPAP 与核心件工艺命门。
- [人形机器人测试流程（L0–L5 六级递进）](../concepts/humanoid-testing-workflow.md) — 分级验证大纲与标准体系对标。
- [Figure AI](../entities/figure-ai.md) · [Agility Robotics](../entities/agility-robotics.md) · [Gemini Robotics](../entities/gemini-robotics.md) · [Boston Dynamics](../entities/boston-dynamics.md) — 海外四个对照案例实体页。
- [人形整机硬件设计纵深路线 Stage 6](../../roadmap/depth-humanoid-hardware-design.md) — 整机集成、验收交付与产线导入衔接。

## 参考来源

- [Zane Hub #434：国内外具身智能机器人进厂技术路线与场景差异（仓库归档与逐项核对）](../../sources/blogs/wechat_zanehub_factory_embodied_robot_routes_cn_vs_overseas_2026-12-30.md) — 原文：<https://mp.weixin.qq.com/s/OSlJR8hH79aYxp5g-CRUtg>（2026-12-30）。
- [Figure AI：F.02 Contributed to the Production of 30,000 Cars at BMW（2025-11-19）](https://www.figure.ai/news/production-at-bmw) · [F.03 Arrives at BMW（2026-06-30）](https://www.figure.ai/news/f-03-at-bmw) — 宝马斯帕坦堡官方数据与 Hall 52 首次演示说明。
- [Agility Robotics：Digit Moves Over 100,000 Totes（2025-11-20）](https://www.agilityrobotics.com/content/digit-moves-over-100k-totes) · [仓库归档](../../sources/sites/agility-robotics.md) — GXO 商业 RaaS 与合规演进。
- [Boston Dynamics：Actions and Agents for Long-Horizon Work（2026-12-16）](https://bostondynamics.com/blog/actions-and-agents-for-long-horizon-work/) — Atlas HMGMA 排序 PoC 指标与三层栈。
- [Gemini Robotics 2.5 官方发布归档](../../sources/blogs/gemini_robotics_25_general_dexterity.md) — 奔驰 POC 与厂商内部评测边界。
- [人形机器人国家标准 GB/T 48317 与 GB/T 48316 官方目录归档](../../sources/sites/humanoid-gb-48317-48316-2026.md) — 首批六项国标编号与实施日期（未通读全文）。
- [ISO 10218-1:2025](https://www.iso.org/standard/73933.html) · [ISO 10218-2:2025](https://www.iso.org/standard/73934.html) — 工业机器人及应用安全标准公开页。

## 推荐继续阅读

- [Boston Dynamics：Actions and Agents for Long-Horizon Work](https://bostondynamics.com/blog/actions-and-agents-for-long-horizon-work/) — 工业长程排序任务（MES 接入、异常恢复、速度瓶颈）最具透明度的官方复盘之一。
- [Figure AI：Production at BMW](https://www.figure.ai/news/production-at-bmw) — 产线连续运行时长如何暴露腕部线缆与热管理硬件短板的一手案例。
- [ISO 10218-1:2025 官方公开页](https://www.iso.org/standard/73933.html) — 核对工业机器人安全范围与移动平台排除条款。
