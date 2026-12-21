---
type: method
tags: [nvh, humanoid, actuator, joint-module, motor, vibration, test-bench]
status: draft
updated: 2026-12-21
summary: "先固定样件和测量边界，再同步采声压、结构振动、转速、扭矩与电流，用工况对照和阶次区分电磁、传动、结构与控制激励。"
original:
  - ../../sources/sites/robot_joint_nvh_test_standards.md
  - ../../sources/papers/he_2025_harmonic_drive_vibration.md
  - ../../sources/papers/soresini_2025_pmsm_current_injection_nvh.md
sources:
  - ../../sources/sites/robot_joint_nvh_test_standards.md
  - ../../sources/papers/he_2025_harmonic_drive_vibration.md
  - ../../sources/papers/soresini_2025_pmsm_current_injection_nvh.md
  - ../../sources/sites/gbt_43200_2023_robot_joint_performance.md
related:
  - ../concepts/motor-dynamometer.md
  - ../concepts/joint-module-self-development-workflow.md
  - ../queries/joint-module-engineer-motor-design-literacy.md
  - ../entities/paper-harmonic-drive-cyclic-load-vibration.md
  - ../entities/paper-pmsm-harmonic-current-injection-nvh.md
---

# 机器人旋转关节 NVH 台架测试 | Robot Rotary Joint NVH Bench Testing

## 一句话定义

在可控转速、扭矩、温度与安装边界下，同步量出关节的声音和结构振动，用转速阶次和单变量对照区分激励源与传递路径。

## 英文缩写速查

| 缩写 | 全称 | 含义 |
|---|---|---|
| NVH | Noise, Vibration and Harshness | 声音、振动和粗糙感；不能只交一个总分贝。 |
| DUT | Device Under Test | 被测电机、关节或安装态组件。 |
| PMSM | Permanent Magnet Synchronous Motor | 永磁同步电机。 |
| PWM | Pulse-Width Modulation | 驱动开关调制，需随数据记录载波配置。 |
| FRF | Frequency Response Function | 激励到响应的频响，辅助识别结构模态。 |
| SPL | Sound Pressure Level | 指定测点的声压级，不是声功率。 |

## 为什么重要

同一声音可能是电机产生的激励、减速器造成的调制，或机架将一个小激励放大。验收问「在明确工况下是否达标」；研发定位问「哪个激励通过哪里被放大」。二者不应共用一个没有工况的 dB(A) 判据。

## 主要技术路线

- **研发定位路线：** 以电机＋驱动为基线，再装入减速器和实际安装边界，观察频线跟哪根轴、哪组电流或哪个结构峰同步变化。
- **验收路线：** 先锁定适用版本、产品或合同限值和完整安装工况，按标准选声压或声功率口径，并保留不确定度、原始数据和不合格复测规则。

## 核心原理与流程

1. **划清边界。** A：电机＋驱动，保持实际壳体、支承与冷却约束，无框定转子不是独立测试总成。B：完整模组加可控输出负载。C：有代表性的法兰、连杆与紧固边界。A/B/C 同步测转速、负载与温度，不直接相减分贝来“扣掉”减速器。
2. **布点与同步。** 麦克风固定距、方向和坐标；壳体靠电机和输出支承侧各布振动点，标注轴向与径向。用可对齐的同一时间基准记录原始声压、三轴加速度、输入轴角度／转速、输出角度／扭矩、相电流、母线与温度。校准并检查过载；采样率由目标频段与抗混叠决定，不把论文的 51.2 kHz 当标准要求。
3. **先对照再定位。** 记录静态背景和匹配工况下的夹具／负载机对照。阶次基准用实测轴速；零速不算阶次，换向时分段用时域峰值、事件窗口或时频图。变速用角域阶次，稳态用窄带谱、频带 RMS 和指定点声压。若要分清相邻低频边带，稳态采集应覆盖多个调制周期。
4. **固定频率与阶次分开看。** 例如输入轴 3000 rpm 是 50 Hz，100 Hz 是 2 阶；12 极电机有 6 对极，同转速下 6 倍电频是 1800 Hz（机械 36 阶）。两例不构成来源判定。阶次随轴速移动，结构峰可能在固定频带被扫过并放大；PWM 相关频带看驱动配置与电流，确认仍需要改变单一条件做对照。

```mermaid
flowchart LR
  A["选 DUT 边界：电机、模组、装机"] --> B["定夹具、负载、温度、传感与背景"]
  B --> C["空载扫速、一致的带载工况、持扭和换向"]
  C --> D["同步采声压、振动、角度／转速、扭矩和相电流"]
  D --> E["稳态窄带／阶次；换向时域；必要时另测频响"]
  E --> F["按激励与路径提出假设，并做单变量复测"]
  F --> G["按工况、测点与指标交验收或研发报告"]
```

## 工程实践

| 最小工况 | 主要输出与用途 |
|---|---|
| 空载双向升／降速 | 频率—转速图与阶次图，找转速相关阶次和共振交叉。 |
| 低速带载正反转、再取代表性稳态转矩—转速点 | 固定母线、控制和温度，记录稳态声压、壳体振动及阶次；电机侧与输出侧都写明。 |
| 零速持扭 | 固定扭矩和观察时间，保存电流及 Hz 谱；关注伺服抖动或驱动开关相关声。 |
| 代表性启停、换向与位置保持 | 按指令和实测过零对齐，记录峰值、事件持续时间、振铃；保持加速度、惯量及控制参数一致。 |

上表是研发筛查建议，不是标准规定。比较两款样件前，约定测距方向、权重及时间窗、扭矩、温度、供电、夹紧边界、背景有效性和重复装夹。稳态可报告指定点 A 计权等效声压、分频带振动与代表阶次；瞬态峰值需标明计权／检波和时间窗。需要跨声场声明噪声源强度时按适用方法测声功率。

### 标准适用边界

- **整关节：** [GB/T 43200-2023](https://openstd.samr.gov.cn/bzgk/std/newGbInfo?hcno=B2E40B3445ACE9E166E8E402E89853AF)；人形专用已发布行业标准见 [SJ/T 12356—2026 公告](https://www.miit.gov.cn/cms_files/filemanager/1226211233/attach/202611/6d2b9d84f80c435fb9c2feff84529863.pdf#page=35)。旋转关节国标 [20255577-T-604](https://std.samr.gov.cn/gb/search/gbDetailed?id=42BB516E6A36281DE06397BE0A0ADAB0) 仍是征求意见计划。
- **电机：** [GB/T 10069.1](https://openstd.samr.gov.cn/bzgk/std/newGbInfo?hcno=A2ECA7B06BE947F9A3B1A3C51549A744) 是噪声测法，[GB/T 10069.3](https://openstd.samr.gov.cn/bzgk/std/newGbInfo?hcno=DD3279FCF94AFA8113482C741E3DCD2B) 是噪声限值；[IEC 60034-14:2026](https://webstore.iec.ch/en/publication/107548) 的无负载轴高范围不能直接套到小型无框电机或带载关节。
- **测点与声源：** [ISO 11201:2010](https://www.iso.org/standard/54908.html) 对应指定位置发射声压，[ISO 3744:2025](https://www.iso.org/standard/80866.html) 在规定声场用包络面声压求声功率。固定 1 m 的单测点不能替代后者。

## 局限

- 近场单点、壳体加速度与整机声功率不能互换；频线相近或多通道相关也不等于因果。负载机和夹具可能污染结果。
- 国内正式标准及部分 IEC/ISO 的完整条款、正式验收条件和限值未通读，征求意见附件未取到。不提供通用合格阈值或合规结论。两篇开放实验论文已通读，本文不是实际测量报告。

## 关联页面

- [电机测功机](../concepts/motor-dynamometer.md)：匹配四象限工况与负载机。
- [关节模组自研流程](../concepts/joint-module-self-development-workflow.md)：对齐装机边界和验收。
- [关节模组工程师的电机设计判断](../queries/joint-module-engineer-motor-design-literacy.md)：把气隙、轴承和驱动约束写进复测配置。
- [谐波减速器边带](../entities/paper-harmonic-drive-cyclic-load-vibration.md)及 [PMSM 电磁声振实验](../entities/paper-pmsm-harmonic-current-injection-nvh.md)：两个独立的实测定位例子。

## 参考来源

- [标准版本与全文缺口](../../sources/sites/robot_joint_nvh_test_standards.md)。
- [谐波减速器原文](https://doi.org/10.3390/machines13121083) · [PMSM 原文](https://doi.org/10.1109/ACCESS.2025.3556334)。

## 推荐继续阅读

- 台架先看谐波论文图 15、表 5 和图 22；如果故障压力来自高速啸叫，再对照 PMSM 论文图 2 与图 5–6 的电流／振动／声压映射。
