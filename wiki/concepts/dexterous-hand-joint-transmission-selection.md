---
type: concept
tags: [dexterous-hand, hardware, actuator, reducer, harmonic-drive, planetary-gear, cycloidal, worm-gear, tendon, linkage, transmission, humanoid]
status: complete
updated: 2026-12-31
topic: [hardware, manipulation]
original:
  - ../../sources/blogs/wechat_zanehub_dexterous_hand_reducer_transmission_2026-12-29.md
  - ../../sources/sites/shadow-dexterous-hand-specs.md
  - ../../sources/sites/last500-20261212-0056-inspire-robots-rh56-dexterous-hand.md
  - ../../sources/papers/orcahand_reading_arxiv_2504_04259.md
sources:
  - ../../sources/blogs/wechat_zanehub_dexterous_hand_reducer_transmission_2026-12-29.md
  - ../../sources/sites/shadow-dexterous-hand-specs.md
  - ../../sources/sites/last500-20261212-0056-inspire-robots-rh56-dexterous-hand.md
  - ../../sources/papers/orcahand_reading_arxiv_2504_04259.md
related:
  - ./joint-module-reducer-difficulty.md
  - ./robot-joint-scheme-selection.md
  - ./dexterous-hand-industry-core-players.md
  - ./dexterous-hand-payload-core-metrics.md
  - ./humanoid-knee-harmonic-drive-limits.md
  - ../overview/humanoid-hardware-101-sensing-end-effectors.md
  - ../entities/shadow-hand.md
  - ../entities/inspire-robots-rh56-dexterous-hand.md
  - ../entities/zhaowei-zwhand-dexterous-hand.md
  - ../entities/orca-hand.md
  - ../entities/tesla-optimus.md
  - ../queries/actuator-drive-chain-selection-loop.md
  - ../../roadmap/depth-humanoid-hardware-design.md
summary: "把灵巧手关节传动拆解为五项手指尺度约束、四条减速路线（多级行星/微型谐波/摆线针轮/蜗杆与微型丝杠）、末端传动（腱绳/连杆/复合）与力控架构耦合四层，并对照 Faulhaber/Maxon 微型行星目录、因时 RH56 手册、Shadow Hand 规格书与 LEAP Hand 论文纠偏原文三处口径偏差。"
---

# 灵巧手关节传动与微型减速结构选型

> **来源与核验口径**：主体框架编译自 [Zane Hub 第 433 篇（2026-12-29）](../../sources/blogs/wechat_zanehub_dexterous_hand_reducer_transmission_2026-12-29.md)，并结合 Faulhaber/Maxon 微型行星目录、Harmonic Drive/Laifual/Nabtesco 公开资料、CMU **LEAP Hand**（`arXiv:2309.06440`）以及本库已通读的 **Shadow Hand**、**因时 RH56**、**ORCA Hand** 一手归档完成核对。作者经验判断与未核实商业数字已单独标出。

## 一句话定义

**灵巧手关节传动与微型减速结构选型**是在毫米级径向空间、亚毫米指尖精度、高频抓握冲击与量产成本约束下，协同匹配**电机级减速结构（多级行星 / 微型谐波 / 摆线针轮 / 蜗杆与微型丝杠）、末端传动（腱绳 / 连杆 / 复合）、执行器布置（远置 vs 关节内置）与力控架构（QDD 电流力觉 vs 关节力矩传感）**的系统级设计问题。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| DoF | Degrees of Freedom | 自由度；需区分主动/耦合/被动（见[灵巧手负载与核心指标](./dexterous-hand-payload-core-metrics.md)） |
| QDD | Quasi-Direct Drive | 准直驱，低减速比、高可回驱性，支持电流估计力觉 |
| BOM | Bill of Materials | 物料清单，整机或整手硬件零部件成本基准 |
| RV | Rotary Vector | 行星一级加摆线针轮二级的精密高刚度减速器 |
| $L_{10}$ | Basic Rating Life (10% failure) | 10% 样本失效前达到的额定疲劳寿命 |
| arcmin | Arcminute | 角分（1° = 60 角分），用于衡量背隙与空程 |

## 为什么重要

- **机械臂关节经验在手指上失效**：手指径向空间只有毫米级，单关节力矩虽在零点几 N·m 以内，却高频承受抓取冲击、硬物堵转与反复启停；杆系会把几角分乃至数度的背隙放大为指尖亚毫米空程，诱发闭环极限环振荡。
- **整手成本权重高**：公开投行与券商拆解摘要普遍将灵巧手置于人形整机 BOM 约 **14%–18%** 区间（如摩根士丹利对 Optimus Gen 2 的 ~17.2% 估算，强烈依赖自由度与触觉配置），一只 20 DoF 级手的驱动与传动单元数超过六轴机械臂 3 倍。
- **避免混淆目录尺度**：直接把中大规格工业行星（效率 90%–97%、背隙 3–10 角分）或谐波尺寸号（如 `CSF-20` 外径约 70 mm）套用到手指执行器，会严重低估实际损耗、发热与末端回差。
- **补齐站内机械传动拼图**：[关节模组减速器的难度拆解](./joint-module-reducer-difficulty.md)聚焦整模组制造一致性，[机器人关节方案选型](./robot-joint-scheme-selection.md)聚焦整机旋转/直线/力控分工，本页下探到**手指毫米级减速结构与末端传动耦合**。

## 核心原理

### 决策架构总览

```mermaid
flowchart TD
  REQ["手指五项约束: 毫米级空间 / 冲击堵转 / 指尖亚毫米精度 / BOM 成本 / 力控与可回驱性"]
  CTRL["1. 力控架构先行: 电流力觉 (QDD 低减速比) vs 关节力矩传感 (允许高减速比)"]
  RED["2. 电机级减速路线: 多级行星 / 微型谐波 / 微型摆线 / 蜗轮蜗杆 / 微型丝杠"]
  DIST["3. 末端传动与布置: 关节内置短链 (连杆或直装) vs 远置长链 (前臂丝杠或电机 + 腱绳)"]
  SYS["4. 按执行单元核算: 电机 + 减速器 + 编码器 + 传感器总扭矩密度、热余量与 LCC"]

  REQ --> CTRL
  CTRL --> RED
  CTRL --> DIST
  RED --> SYS
  DIST --> SYS
  DIST -.->|"传动链越长，对中间减速精度与张紧补偿要求越高"| RED
```

### 一、四条减速路线：宏观典型值 vs 微型尺度一手核对

原文给出了行业目录级典型区间，但**把中大规格工业行星参数直接放入手指选型表会带来显著偏差**。下表将作者表内宏观典型区间与微型/具体公开目录并列对照：

| 维度 | 多级行星（原文宏观值） | **微型行星（6–8 mm 目录核对）** | 谐波（含微型杯/帽型） | 摆线针轮 / RV | 蜗轮蜗杆 |
|---|---|---|---|---|---|
| **代表参考** | 中大规格精密工业行星 | **Faulhaber 06/1, 08/1; Maxon GP 6/GP 8** | Harmonic Drive CSF-mini / Laifual 微型 | Nabtesco RV / 早期微型无针摆线 | 单头钢蜗杆-铜蜗轮 |
| **单级减速比** | 3:1–10:1（多级可 >100:1） | 约 4:1/级（多级可至 1,000:1+） | 30:1–100:1（部分至 160:1） | 30:1–100:1+ | 20:1–60:1+ |
| **传动效率** | 90%–97% | **1 级 88%–90%；2 级 77%–81%；3 级 68%–76%；4 级 60%–73%；5–6 级 48%–59%** | 80%–90%（重载区间；轻载偏低） | 85%–95% | 40%–70%（自锁时常 **<50%**） |
| **空载背隙** | 3–10 角分 | **0.6°–3°（约 36–180 角分，随级数累积）** | **≤1 角分**（零背隙弹性啮合） | 1–3 角分（精密 RV ≤1 角分） | 较大（磨损后需补偿） |
| **抗冲击能力** | 3–5× 额定扭矩 | 视金属/钢齿与轴承配置而定 | 2–3× 额定扭矩（柔轮易疲劳） | **瞬时急停/冲击可达 5×**（日常加减速常约 2.5×） | 静态可自锁 |
| **额定寿命 ($L_{10}$)** | 2–3 万小时 | 永久脂润滑，强依赖转速/径向载/温升 | 7,000–10,000 小时 | 工业级长寿命（原文称 5 万+ h，微缩待验） | 中等（滑动磨损发热） |
| **核心短板** | 堆级数拉长轴向尺寸 | **多级效率骤降、背隙放大、发热集中** | 薄壁柔轮交变疲劳；微型化加工/热处理单价高 | 偏心与针齿壳难做薄，微型供应链不成熟 | 效率低发热大；**振动下自锁可能失效** |

- **微型谐波命名防坑**：行业型号里的数字（如 `CSF-20`）通常对应规格/节圆代号（外径约 70 mm），真正直径 ~16–25 mm 的微型杯型谐波属于 **Size 3 / 5 / 8** 级系列。
- **蜗轮蜗杆自锁判据**：静态自锁条件为导程角 $\gamma \le \phi = \arctan(\mu)$；单头低导程角必然把正传动效率压低（通常低于 50%），且**冲击或振动会降低有效摩擦系数导致静态自锁松脱**，涉及安全防坠/断电保载不能只依赖蜗杆自锁。
- **微型丝杠分流路线**：把旋转转为直线推拉，承载与精度优于蜗杆（行星滚柱丝杠承载高于滚珠丝杠），但微型加工门槛与成本高；适合与腱绳或连杆组成复合架构。

### 二、末端传动与执行器布置的耦合

- **腱绳传动（远置驱动）**：电机集中于前臂或掌心，远端指节轻巧、易塞入 20+ DoF，代价是蠕变、摩擦迟滞与张紧维护。**Shadow Dexterous Hand（Electric, Sep 2025）** 官方规格为 24 关节 / 20 主动 DoF、前臂 20 台 Maxon 电机驱动 **40 根对抗肌腱**（$2N$ 构型）并配 40 路张力传感器；数学上单向腱绳理论下限为 $N+1$ 根，商业对抗式方案常取 $2N$。
- **连杆传动 / 关节内置**：刚度高、无蠕变、模块化直接，代价是手指变粗或扩自由度边际成本高。CMU 的 **LEAP Hand**（`arXiv:2309.06440`）将 **16 个 ROBOTIS Dynamixel XC330-M288-T** 智能舵机（自带减速齿轮箱，非无框直驱）直接内置于手部关节，BOM 约 `$2,000`、约 4 小时装配。
- **复合路线**：用电机 + 微型丝杠/行星/谐波承担减速与大推力，再用腱绳或连杆完成远端柔性排布。公开报道与专利披露显示特斯拉 Optimus 手部正由 Gen 2（11 DoF）向 Gen 3（22 DoF、前臂远置执行器 + 丝杠 + 腱绳）演进，但完整量产规格书与长期耐久数据尚未公开。
- **耦合规律**：**传动链越长，摩擦/蠕变/弹性误差越难仅靠指端编码器消除，对中间减速级的精度与预紧一致性要求越高**。

### 三、力控架构与三时间尺度演进

- **力控哲学锁定减速比区间**：
  - **QDD“电流即力觉”路线**：要求低减速比、高反驱效率，天然倒向少级行星或低减速比舵机；代价是需要更大电机与更高热余量。
  - **关节力矩传感器路线**：允许高减速比，谐波在紧凑体积与零背隙上的优势凸显；代价是增加力矩传感、标定与装配复杂度（原文称占旋转执行器成本约三成，属未获统一拆解证实的经验说法）。
- **三个时间尺度判断（作者观点，结合公开产业进展标注）**：
  - **短期（1–3 年）**：多级行星（含“空心杯 + 行星 + 丝杠”微型电缸）仍是量产放量主力，由成熟齿轮供应链与交付稳定性决定；Omdia 估计 2025 年全球人形机器人出货约 **1.3 万台**（`~13,318 台`），而 IDC 口径约 **1.8 万台**。
  - **中期（3–5 年）**：国产微型杯型谐波（Size 3/5/8 级）降本后，将按自由度逐个渗透拇指对掌、食指远端、手腕等高精度敏感位点，而非整手一刀切替换。
  - **并行支线**：微型无针摆线面向长时高冲击工业手；**复合传动**（按自由度分工混搭行星/谐波/丝杠/腱绳/连杆）最可能成为高自由度灵巧手常态。

## 工程实践

### 可操作选型五步清单

1. **先锁力控架构，再定减速比区间**：明确走电流力觉（低减速比、重反驱）还是力矩传感器（允许高减速比），不要先挑齿轮再补力控。
2. **用实测微型目录核算多级效率与背隙**：若采用 `<10 mm` 多级行星，按级数连乘查实际效率（例如 3–4 级常降至 `60%–76%`）并核算连续温升与指尖折算空程，不要套用工业大规格行星的 `95% / 3 角分`。
3. **高精度自由度预留微型谐波法兰接口**：结构封装阶段对拇指对掌、手腕等自由度预留微谐波升级路径，避免后期改掌骨/指节模具。
4. **抓握冲击按 3–5× 额定扭矩校核并区分急停值**：分别核对柔轮疲劳（交变应力）、摆线瞬时容许扭矩 vs 日常加减速扭矩；蜗杆自锁不得作为唯一安全制动。
5. **腱绳方案把再张紧与维护写进结构，按执行单元算总账**：对比“电机 + 减速器 + 丝杠/腱绳 + 编码器 + 传感器”整体执行单元的扭矩密度、热余量与全生命周期维护成本（参考 [ORCA Hand](../entities/orca-hand.md) 的棘轮再张紧设计）。

### 代表灵巧手传动架构核对表

| 平台 / 型号 | 自由度与布置 | 核对后的传动与驱动结构 | 开源 / 证据边界 |
|---|---|---|---|
| **[因时机器人 RH56](../entities/inspire-robots-rh56-dexterous-hand.md)** | 6 DoF / 12 关节 | **微型伺服电缸**（空心杯 + 行星减速 + **丝杠直线传动** + 驱控传感一体）推拉连杆 | 商业闭源；依据已通读用户手册（`PRJ-02-TS-U-001`）与官网结构说明 |
| **[兆威机电 ZWHAND](../entities/zhaowei-zwhand-dexterous-hand.md)** | LM06 / DM17 / DM20，关节内置短链 | 微型电机 + 小模数齿轮/微型减速器 + 传感器集成（Zane Hub #380 表述） | 商业闭源；参数未独立核对企业手册 |
| **[Shadow Hand (Electric)](../entities/shadow-hand.md)** | 24 关节 / 20 主动 DoF，前臂远置 | 20 台 Maxon DC 电机 + **40 根对抗肌腱** + 40 路张力传感 | 商业硬件；`sr_common` 模型/消息开源，底层 Smart Motor PIC 固件 NDA 闭源 |
| **LEAP Hand（CMU）** | 16 DoF，关节内置 | 16 个 **ROBOTIS Dynamixel XC330-M288-T** 智能舵机（自带齿轮箱） | **已开源**（`github.com/leap-hand`，`arXiv:2309.06440`） |
| **[ORCA Hand](../entities/orca-hand.md)** | 17 关节（17 驱动），远置肌腱 | 肌腱驱动 + 棘轮再张紧机构（四指抓握 10.5 kg，限流 600 mA） | 论文 `arXiv:2504.04259v2` 已通读 |
| **[Tesla Optimus](../entities/tesla-optimus.md)** | Gen 2 11 DoF → Gen 3 22 DoF（报道） | 报道/专利披露前臂远置执行器 + 丝杠 + 腱绳复合 | 闭源；未发布量产工程白皮书，细节待核 |

## 局限与风险

### 对原文的明确纠偏与未核实项

- **纠偏 1（因时机器人架构过简）**：原文将兆威机电与因时机器人并列为“空心杯 + 精密行星减速箱 + 编码器”同轴集成；实际因时 RH56 采用**含丝杠的微型伺服电缸**（旋转→直线），选型与效率模型不可与纯旋转行星直驱混用。
- **纠偏 2（行星效率与背隙尺度混淆）**：原文表格 `90%–97%`、`3–10 角分` 对 6–8 mm 微型多级行星偏乐观；Faulhaber/Maxon 目录显示 3–5 级微型行星效率降至 `52%–76%`、背隙达 `0.6°–3°`。
- **纠偏 3（谐波命名与尺寸对应）**：型号数字 `20`（如 `CSF-20`）并非 20 mm 外径（约 70 mm），选型须核对实际外径与柔轮厚度（Size 3/5/8 才对应约 16–25 mm 级）。
- **口径补全**：2025 年全球人形出货量“约 1.3 万台”对应 **Omdia** 口径（`~13,318 台`），而 **IDC** 口径约 `1.8 万台`；商业推广（知识星球 259 元/年）已剥离。
- **未核实条目（不作本库基准）**：国产谐波份额“2022 年 15% → 38%”、日系价格比“40%–60%”、关节力矩传感器“占旋转执行器成本三成”、“腱绳三个月内吃掉背隙指标”等均缺乏统一权威一手口径，工程定型前须回到厂商报价单与实测寿命曲线。

## 关联页面

- [关节模组减速器的难度拆解](./joint-module-reducer-difficulty.md) — 谐波/RV/行星的设计、制造与一致性三层难度
- [机器人关节方案选型](./robot-joint-scheme-selection.md) — 整机旋转/直线/力控方案与七步校核链路
- [灵巧手行业核心企业与工程约束（Zane Hub 综述）](./dexterous-hand-industry-core-players.md) — 五模块、四类阵营与 12 家企业索引
- [灵巧手负载与核心指标](./dexterous-hand-payload-core-metrics.md) — 六层自由度定义与抓握/自锁/耐久测试口径
- [人形膝/腿主承力链为何通常避开谐波减速器](./humanoid-knee-harmonic-drive-limits.md) — 与上肢/手指工况形成对照
- [关节反驱性与准直驱透明性](./joint-backdrivability.md) — 整机关节反驱力矩、双向效率耦合、摩擦反射与行星/3K/谐波/RV 对比（含 Zane Hub #435 勘误）
- [Humanoid Hardware 101 · 06：传感与末端执行器](../overview/humanoid-hardware-101-sensing-end-effectors.md) — 末端执行器手指谱系与触觉方案
- [Shadow Hand](../entities/shadow-hand.md) · [因时 RH56](../entities/inspire-robots-rh56-dexterous-hand.md) · [兆威 ZWHAND](../entities/zhaowei-zwhand-dexterous-hand.md) · [ORCA Hand](../entities/orca-hand.md) · [Tesla Optimus](../entities/tesla-optimus.md)
- [人形整机硬件设计纵深路线](../../roadmap/depth-humanoid-hardware-design.md) — Stage 1 构型与机械布局挂载
- [执行器驱动链选型闭环](../queries/actuator-drive-chain-selection-loop.md) — 从电机/驱动到底软与传动链的系统级闭环参考

## 参考来源

- [Zane Hub 第 433 篇来源归档（含逐项核对表）](../../sources/blogs/wechat_zanehub_dexterous_hand_reducer_transmission_2026-12-29.md)（原文：<https://mp.weixin.qq.com/s/Cdm2Wr6aBoEFb3J6DSvWFA>，2026-12-29）
- [Shadow Dexterous Hand 规格书归档](../../sources/sites/shadow-dexterous-hand-specs.md) · [产品页](https://shadowrobot.com/dexterous-hand-series/)
- [因时机器人 RH56 手册归档](../../sources/sites/last500-20261212-0056-inspire-robots-rh56-dexterous-hand.md)
- [ORCA Hand 论文全文归档（arXiv:2504.04259v2）](../../sources/papers/orcahand_reading_arxiv_2504_04259.md)
- [LEAP Hand 论文（arXiv:2309.06440，RSS 2023）](https://arxiv.org/abs/2309.06440) · [项目页](https://v1.leaphand.com/) · [GitHub](https://github.com/leap-hand)
- [Faulhaber Series 06/1 微型行星目录](https://eshop.faulhaber.com/en/06-1/Serie-06-1) · [Laifual Drive 官网](https://www.laifualdrive.com/)

## 推荐继续阅读

- [LEAP Hand: Low-Cost, Efficient, and Anthropomorphic Hand for Robot Learning (RSS 2023)](https://arxiv.org/abs/2309.06440) — 关节内置智能舵机短传动链代表
- [Shadow Dexterous Hand Series](https://shadowrobot.com/dexterous-hand-series/) — 前臂远置对抗肌腱驱动旗舰规格
