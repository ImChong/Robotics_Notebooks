---
type: concept
tags: [dexterous-hand, payload, metrics, end-effector, humanoid-hardware, evaluation]
status: complete
updated: 2026-12-22
summary: "用不同抓取姿态、限流条件和接触约束区分抓握、钩提和自锁载荷。用智元、RH56 与 ORCA 手的原始记录核对自由度和耐久口径。"
original:
  - ../../sources/sites/agibot-visual-tactile-hand-2024.md
  - ../../sources/sites/last500-20261212-0056-inspire-robots-rh56-dexterous-hand.md
  - ../../sources/papers/orcahand_reading_arxiv_2504_04259.md
  - ../../sources/papers/modern_robotics_textbook.md
sources:
  - ../../sources/sites/agibot-visual-tactile-hand-2024.md
  - ../../sources/sites/last500-20261212-0056-inspire-robots-rh56-dexterous-hand.md
  - ../../sources/papers/orcahand_reading_arxiv_2504_04259.md
  - ../../sources/papers/modern_robotics_textbook.md
  - ../../sources/blogs/wechat_zane_hub_dexterous_hand_payload_core_metrics_2026-10-15.md
related:
  - ./dexterous-hand-industry-core-players.md
  - ./dexterous-kinematics.md
  - ./tactile-sensing.md
  - ./force-control-basics.md
  - ./contact-force-loop-bandwidth.md
  - ../overview/humanoid-hardware-101-sensing-end-effectors.md
  - ../overview/humanoid-hardware-101-linear-transmission-bearings.md
  - ../queries/embodied-eval-benchmark-selection-loop.md
---

# 灵巧手负载与核心指标

## 一句话定义

灵巧手负载是手在给定抓取方式、物体、运动轨迹与持续时间下能稳定携带的质量。比较前要先区分主动抓握、自锁提拉与动态搬运。

## 英文缩写速查

| 缩写 / 术语 | 英文全称 | 简要说明 |
|-------------|----------|----------|
| DoF | Degrees of Freedom | 自由度；文中拆成运动学/驱动/独立控制/耦合/被动/腕部六层 |
| Payload | Payload Capability | 最大静/动态负载，受摩擦、姿态、重心、加速度共同影响 |
| Power / Pinch grasp | 包络抓 / 指尖捏 | 接触位置与参与手指不同，需分别测试 |
| MTBF | Mean Time Between Failures | 平均无故障时间 = 规定期间寿命单位总数 / 故障总次数 |
| FMEA | Failure Mode and Effects Analysis | 故障模式与影响分析（IEC 60812） |
| SDK | Software Development Kit | 供货范围中是否含软件开发包 |

## 为什么重要

[智元的技术说明](../entities/agibot-skillhand.md)对同一只五指手分别列出 5 kg 整手抓握和 30 kg 自锁提拉。用后者估算换姿态搬运能力，会把锁止结构的承载能力误当成主动夹持能力。

## 核心机制

以两指水平对捏、接触面竖直的静态模型为例，物体重量由向上的摩擦力平衡。若每指法向力为 $N$、摩擦系数相同且为 $\mu$，防滑的必要条件为 $mg\leq 2\mu N$。质心偏置时还要满足力矩平衡。钩提或包络抓取会改变接触方向，这个式子就不能直接套用。

## 工程实践

| 一手记录 | 报告值 | 比较时要保留的条件 |
|---|---|---|
| 智元 19 自由度手 | 整手抓握 5 kg、自锁提拉 30 kg | 厂商未公布物体表面和持续时间，分成两项记录 |
| ORCA 手论文 v2 | 四指抓握 10.5 kg、单食指钩提 2 kg | 位置模式，限流 600 mA。两项的手指数与接触形态都不同 |
| ORCA 手连续实验 | 2.5 小时内抓取 2,250 次 | 每 4 秒抓取一次毛绒玩具，不能推算满载循环寿命 |

把物体、姿态和轨迹固定，分别报告抓稳、提起、搬运、释放四步的成功次数与试验总数。记录滑落发生在哪一步，比只写最大重量更有助于区分接触、运动与控制问题。

## 一、负载的三种口径

| 口径 | 含义 | 要点 |
|------|------|------|
| 抓握力（Grip Force） | 整手在特定姿态下各指协同施加的合力 | 强依赖姿态；孤立发布无意义 |
| 指尖力 / 手指输出力 | 整手固定，单指持续按压测力计的最大力 | 相对干净、可复现 |
| 最大静/动态负载 | 最贴近应用、最易夸大 | 受摩擦、姿态、重心、加速度共同影响 |

负载进一步区分三个量：**主动力**（手指主动施加，取决于执行器与传动）、**被动载荷**（静止/半夹持下可承受的重量，取决于结构刚性）、**额定动态负载**（规定轨迹与加速度下可持续携带的质量）。

质量以 kg 记录，接触力以 N 记录。即使已知重力加速度，物体重力也不能直接当成某一手指需要施加的法向力。

## 二、自由度的六层含义

| 层次 | 含义 |
|------|------|
| 运动学自由度 | 结构上可实现的独立运动数 |
| 驱动自由度 | 由执行器主动驱动的轴数 |
| 独立控制自由度 | 不与他轴联动、可单独指令的轴数 |
| 耦合自由度 | 经齿轮/连杆/腱索从属于其他关节 |
| 被动自由度 | 靠外力和弹簧自适应、不可直接控制 |
| 腕部自由度 | 属于腕部而非手指的轴 |

- **全驱动**：每关节独立执行器，控制最细，但数量、重量、成本、热负荷同步上升；**欠驱动**：少量执行器带动多关节，靠耦合实现自适应包络抓取。
- **同一手册内对照。** 因时 RH56 手册列出 12 个物理关节和 6 个自由度，DF、BF 的抓力规格也不同。智元采用另一种描述，报告 19 个自由度，其中 12 个主动。不能把这两个“12”当作同一指标。

## 三、力控、重复性与感知

- **力控。** 在相同姿态下比较最小稳定接触力、稳态误差、超调和达到目标的时间。命令挡数只表示输入有多细。
- **重复性。** 指定指尖参考点，分别记录从两个方向接近同一目标的位置散布，检查回差和温升影响。
- **感知。** 标明指尖、指腹或掌面的覆盖、量程、分辨率和漂移。ORCA 手在五个指尖布置薄膜压阻传感器，不能由此推断掌面接触也可测。

## 四、轻量化与负载自重比

先明确分母是否包括腕部、外置驱动、控制器和散热组件。驱动移到前臂能减小手部质量，机械臂实际承受的总质量仍需单独报告。

## 五、传动与维护

比较刚性传动与腱绳传动时，分别记录换向回差和复位误差。ORCA 手有棘轮再张紧机构，耐久记录应写明中途是否张紧、换绳或重新标定。

## 六、测试条件与评价流程

- 铁律：测试条件与方法一致时数字才可比（指尖力随手指伸直/弯曲而异；耐久「次数」随是否带载、是否含碰撞而异）。
- **三阶段评估**：规格评估（结构参数与公开规格）→ 单项性能测试（手指力、抓握力、速度、传感器）→ 任务性能测试（真实物体与任务的成功率、节拍、误动作率、耐久）。
- **三类系统边界**：手本体（腕部法兰以下）；实际安装系统（含腕部适配器、线缆、控制器、前臂执行器、散热）；产品供货范围（是否含传感器、SDK、支架、保修与支持）。
- **复现记录至少保留**：产品名与硬件版本、左/右手、固件版本、控制模式、指尖与传感器类型、供电电压、电流/扭矩限值、控制周期、环境温度、物体类型与表面状态、测试前关节温度、机械臂与支架型号、软件版本。

## 七、指标记录清单

| 维度 | 建议指标 | 口径要求 |
|------|----------|----------|
| 力量 | 手指输出力、抓握力、被动载荷 | 标注抓取姿态、是否含加速度 |
| 自由度 | 主动/独立控制/耦合/被动分列 | 拒绝只标一个总数 |
| 力控 | 力分辨率（挡位/牛顿）、力控精度、带宽 | 注明传感器方案与闭环类型 |
| 精度 | 重复定位精度、批次离散度 | 注明负载与温度 |
| 感知 | 触觉分辨率、覆盖位置、长期漂移 | 注明量程与标定方式 |
| 可靠性 | 负载循环寿命、MTBF、失效判据 | 注明带载状态与样本量 |
| 轻量化 | 整手质量、负载自重比 | 明确系统边界 |
| 效率 | 功率密度、续航、温升 | 注明工作占空比 |
| 集成 | 通信接口、控制周期、掉电自锁 | 注明是否需外部控制器 |
| 成本 | 完整配置价格 | 明确供货范围与许可 |

清单沿用 Zane Hub 文章的选题，按上面的实测条件重新组织。原刊未取得可核对的全文，未采用其中的行业精度、寿命或厂商排名。

## 机制与关系图

```mermaid
flowchart TD
    Bound["统一评价前提: 声明测试条件与三类系统边界 (手本体 / 含前臂安装系统 / 供货范围)"] --> Gate["第一层门槛指标"]
    Gate --> G1["力量三口径: 抓握力 / 指尖力 / 主被动与动态负载"]
    Gate --> G2["自由度六层拆解: 运动学/驱动/独立/耦合/被动/腕部"]
    G1 --> Diff["第二层差异化能力"]
    G2 --> Diff
    Diff --> D1["力控能力 (最小可控力与闭环带宽)"]
    Diff --> D2["重复定位精度与批次离散度"]
    Diff --> D3["触觉覆盖、分辨率与长期漂移"]
    D1 --> Long["第三层长期价值: 可靠性 MTBF / 轻量化负载自重比 / 热效率与传动匹配"]
    D2 --> Long
    D3 --> Long
```

## 局限与风险

厂商规格和实验论文的对象、抓法与失效定义都不同。现有资料不足以做跨型号排名，也不能把短时测试结果当成额定工作载荷。

## 关联页面

- [灵巧手行业核心企业与工程约束（Zane Hub 综述）](./dexterous-hand-industry-core-players.md) — 五模块、四类阵营与四个工程矛盾（作者表述，未核实）
- [灵巧手关节传动与微型减速结构选型](./dexterous-hand-joint-transmission-selection.md) — 毫米级减速结构、背隙/蠕变与远置/内置架构选型

- [灵巧手运动学](./dexterous-kinematics.md)：自由度、抓取构型的运动学基础
- [触觉感知](./tactile-sensing.md)：触觉分辨率、覆盖与漂移
- [力控基础](./force-control-basics.md)：力闭环与最小可控力
- [接触力环带宽](./contact-force-loop-bandwidth.md)：力控带宽与过冲
- [Humanoid Hardware 101：感知与末端执行器](../overview/humanoid-hardware-101-sensing-end-effectors.md)
- [Humanoid Hardware 101：直线传动与轴承](../overview/humanoid-hardware-101-linear-transmission-bearings.md)：丝杠等传动背景
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md) — 评测基准在选型闭环中的定位与取舍

## 参考来源

力学和实例依据[智元视触觉五指手说明](../../sources/sites/agibot-visual-tactile-hand-2024.md) · [因时 RH56 手册](../../sources/sites/last500-20261212-0056-inspire-robots-rh56-dexterous-hand.md) · [ORCA 手负载与耐久实验](../../sources/papers/orcahand_reading_arxiv_2504_04259.md) · [《Modern Robotics》§12.2 接触与摩擦锥](../../sources/papers/modern_robotics_textbook.md)

- [Zane Hub：机器人灵巧手「卷」负载能力，其核心指标还应是什么？](../../sources/blogs/wechat_zane_hub_dexterous_hand_payload_core_metrics_2026-10-15.md)（原文：https://mp.weixin.qq.com/s/NpZV3edmsoHA65-PjTdLYA ，2026-10-15，个人观点）

## 推荐继续阅读

- [dexterous-hand-industry-core-players](./dexterous-hand-industry-core-players.md)
- [dexterous-kinematics](./dexterous-kinematics.md)
