---
type: concept
tags: [hardware, actuator, qdd, backdrivability, planetary-gear, harmonic-drive, force-control, humanoid, reducer, wechat]
status: complete
updated: 2026-12-31
topic: [hardware]
original:
  - ../../sources/blogs/wechat_zanehub_planetary_joint_backdrivability_2026-12-31.md
sources:
  - ../../sources/blogs/wechat_zanehub_planetary_joint_backdrivability_2026-12-31.md
  - ../../sources/papers/low_cost_modular_actuator_katz_mit_2018.md
related:
  - ./robot-joint-scheme-selection.md
  - ./joint-module-reducer-difficulty.md
  - ./harmonic-reducer-efficiency.md
  - ./humanoid-knee-harmonic-drive-limits.md
  - ./dexterous-hand-joint-transmission-selection.md
  - ./joint-friction-models.md
  - ../overview/humanoid-actuator-102-gear-reflected-inertia.md
  - ../overview/hub-actuator-drive-chain.md
  - ../overview/hub-contact-force-control.md
  - ../entities/planetary-joint-force-control-zane-hub.md
  - ../entities/paper-low-cost-modular-actuator-katz.md
  - ../entities/unitree-g1.md
  - ../../roadmap/depth-humanoid-hardware-design.md
  - ../../roadmap/depth-torque-motor-design.md
summary: "系统定义机器人关节反驱性（反驱力矩、双向效率耦合与自锁边界），澄清其与背隙/柔顺的正交关系，纠偏 Zane Hub #435 中的摩擦折算公式倒置、GB/T 41400 张冠李戴、Schaeffler CES 2026 卖点反转与 MIT Cheetah 0.25 N 指标归因错误，并给出行星/3K/谐波/RV/摆线对比与混搭选型判据。"
---

# 关节反驱性与准直驱透明性（Joint Backdrivability）

> **来源与核验口径**：主体框架编译自 [Zane Hub 第 435 篇（2026-12-31）](../../sources/blogs/wechat_zanehub_planetary_joint_backdrivability_2026-12-31.md)，并结合 MIT Cheetah 经典文献（Wensing et al., *IEEE T-RO* 2017）、Bilateral Drive Gear（Matsuki, Nagano & Fujimoto, *IEEE/ASME T-MECH* 2019）、Katz 2018 thesis（本库已通读）、Harmonic Drive 官方技术文档及中国国家标准信息平台公开记录完成逐项核验与勘误。

## 一句话定义

**关节反驱性（Backdrivability）**是指输出端施加的外部力矩能够穿过减速传动链反向推动电机转子旋转的能力，由**反驱启动力矩 $T_{\text{backdrive}}$**、**反向传动效率 $\eta_{\text{bwd}}$** 与**输出端等效反射惯量 $J_{\text{ref}} = N^2 J_{\text{rotor}}$** 共同决定。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| QDD | Quasi-Direct Drive | 准直驱执行器：大扭矩电机配低减速比（典型 5:1–20:1），以高反驱与力透明为特征 |
| SEA | Series Elastic Actuator | 串联弹性执行器：电机与负载间串弹性元件测力，触感柔顺但带宽受弹性模态限制 |
| RV | Rotary Vector | 行星一级加摆线针轮二级的精密高刚度减速器，抗冲击强但反向近自锁 |
| FOC | Field-Oriented Control | 磁场定向控制：靠相电流闭环实现电磁力矩调节，是无传感力控的基础 |
| IMF | Impact Mitigation Factor | 冲击缓解因子（Wensing et al., 2017），量化足端冲击时转子与传动链的卸力能力 |
| HRI | Human-Robot Interaction | 人机物理交互，依赖关节在碰撞与拖动下能迅速顺势让开 |
| GB/T | 国家推荐性标准 | 中国国家推荐性标准前缀；选型时须核验现行版本号与实际适用范围 |

## 为什么重要

- **力控透明度的硬约束**：高减速比与高摩擦会把外部接触力挡在减速器之外，电机电流不再诚实反映末端受力；这一物理损失无法靠后端控制算法完全补回。
- **动态冲击与安全合规前提**：双足步态落地与协作碰撞本质是高频冲击事件。反驱性好的关节让转子在冲击瞬间顺势退让，降低齿面剪切载荷，并在断电/急停后允许人工搬动复位。
- **补齐站内传动选型拼图**：[Actuator 102 · 03：减速与反射惯量](../overview/humanoid-actuator-102-gear-reflected-inertia.md)聚焦 $N^2$ 惯量陷阱，[谐波减速器效率计算](./harmonic-reducer-efficiency.md)聚焦正向轻载损耗，[行星关节力控问题](../entities/planetary-joint-force-control-zane-hub.md)聚焦机械臂误差拆解；本页把**双向效率耦合、摩擦反射、自锁边界与跨机构反驱机理**收敛为统一框架。

## 核心原理

### 1. 反驱性指标与概念辨析（不是背隙，也不是柔顺）

工程上用两个互补指标度量反驱性：

- **反驱启动力矩** $T_{\text{backdrive}}$：电机不通电（且绕组开路，避免反电势短路阻尼混入）时，使输出端由静止开始转动所需的最小外部力矩。
- **反向传动效率** $\eta_{\text{bwd}} = P_{\text{returned}} / P_{\text{applied}}$：功率从输出端反向传回电机输入端的比例。

**必须与两个常混淆概念正交剥离**：

| 概念 | 物理本质 | 典型反例 |
|------|----------|----------|
| **反驱性（Backdrivability）** | 能量反向穿透减速器驱动转子的能力（动态阻力 + 惯量 + 效率） | 高质量 QDD 模组零背隙、高刚性，但外力可轻松推动 |
| **背隙 / 回差（Backlash）** | 齿侧几何间隙造成的换向空行程 | 有背隙只是局部松动，啮合后若摩擦/速比极大仍推不动 |
| **柔顺性（Compliance）** | 串联弹性元件蓄能带来的“弹簧感”（刚度属性） | 装有 SEA 的关节摸起来很“软”，但其高比减速器本体仍可能极难反驱 |

### 2. 双向效率耦合与自锁边界

在常规对称库仑齿面损耗模型下，正向传动效率 $\eta_{\text{fwd}}$ 与反向传动效率 $\eta_{\text{bwd}}$ 近似满足：

$$
\eta_{\text{bwd}} \approx 2 - \frac{1}{\eta_{\text{fwd}}} = \frac{2\eta_{\text{fwd}} - 1}{\eta_{\text{fwd}}}
$$

- 当 $\eta_{\text{fwd}} > 0.5$ 时，$\eta_{\text{bwd}} > 0$，传动链理论**可反驱**；且 $\eta_{\text{fwd}}$ 越高，$\eta_{\text{bwd}}$ 越接近 $\eta_{\text{fwd}}$（例如单级行星 $\eta_{\text{fwd}}=0.96 \Rightarrow \eta_{\text{bwd}}\approx 0.958$，而 $\eta_{\text{fwd}}=0.70 \Rightarrow \eta_{\text{bwd}}\approx 0.571$）。
- 当 $\eta_{\text{fwd}} \le 0.5$ 时，$\eta_{\text{bwd}} \le 0$，进入理论**自锁区**（常见于低导程角单头蜗轮蜗杆或粗/细导程滑动丝杠）。
- **工程边界**：实际谐波/摆线等弹性或复合传动在轻载下固定损耗占主导，不能机械套用单一常数 $\eta_{\text{fwd}}$。例如 [Harmonic Drive 官方资料](https://www.harmonicdrive.net/)明确指出谐波**理论非自锁**，垂直悬载轴仍必须配备外部抱闸；而静态自锁机构在**振动或冲击**下仍可能滑脱，不能替代安全制动器。

### 3. 两道物理关卡：摩擦折算（含原文公式勘误）与 $N^2$ 反射惯量

外部接触力想反向加速电机转子，必须同时克服**摩擦损耗**与**反射惯量**：

1. **摩擦折算到输出端（纠正原文倒置公式）**
   - *原文勘误*：Zane Hub #435 写作 `T_friction,output ≈ T_friction,motor / (N × η_fwd)`。**该式量纲方向错误**（除以 $N$ 会推出“100:1 减速把电机摩擦缩小百倍”，与其后文“减速比越高阻力越大”直接矛盾）。
   - **正确关系**：正向驱动时 $T_{\text{out}} = \eta_{\text{fwd}} N (T_m - T_{f,m})$；反向驱动（输出推电机）时，电机侧静摩擦折算到输出端需**乘以** $N$，即：
     $$
     T_{\text{out,bwd}} \approx \frac{N}{\eta_{\text{bwd}}} \, T_{f,m} + T_{f,\text{out}}
     $$
     （其中 $T_{f,m}$ 为输入/电机侧摩擦，$T_{f,\text{out}}$ 为输出轴承与密封等固有摩擦）。减速比 $N$ 越大、反向效率 $\eta_{\text{bwd}}$ 越低，输出端反驱阻力急剧升高。

2. **转子反射惯量（按 $N^2$ 平方放大）**
   $$
   J_{\text{ref}} = N^2 J_{\text{rotor}}
   $$
   | 典型减速比 $N$ | 相对裸转子惯量放大 $N^2$ | 代表方案与核对说明 |
   |---:|---:|---|
   | `5.8:1` | `×34` | MIT Cheetah 单级行星（$J_{\text{ref}} \approx 0.0102\ \mathrm{kg\cdot m^2}$，Wensing et al., 2017） |
   | `6:1` | `×36` | [MIT Mini Cheetah / Katz 2018](../entities/paper-low-cost-modular-actuator-katz.md) 单级行星（$J_{\text{ref}} \approx 0.0023\ \mathrm{kg\cdot m^2}$） |
   | `~15:1`–`22.5:1` | `×225`–`×506` | [Unitree G1](../entities/unitree-g1.md) 两级行星（原文称约 `15:1`；公开拆解显示大负载关节实测约 `20.58:1–22.5:1`） |
   | `50:1` | `×2,500` | 小规格谐波减速器 |
   | `100:1` | `×10,000` | 常规工业谐波减速器 |

### 4. 为何行星结构反驱性最好（与 3K / 谐波 / RV / 摆线对比）

```mermaid
flowchart LR
  M["低惯量扁平无框电机"] -->|"正向: τ_out = η_fwd · N · (τ_m - τ_f,m)"| G["刚性行星轮系 (滚动啮合 · 2-6轮分流 · 1-2级)"]
  G -->|"短路径 · 高 η_fwd"| L["关节输出与外部环境"]
  L -->|"反向: 低反射惯量 N²·Jr + 高 η_bwd"| G
  G -->|"电流感知力矩 / 冲击卸力"| M
  LIMIT["物理权衡: 低 N 保透明与抗冲击 / 无自锁 · 大电机增重 · 悬停持续铜损发热"] -.-> M
```

行星结构在同减速比下保持最低反驱损耗的四项根因：**刚性齿面以滚动啮合为主**（避免柔轮薄壁周期弹性变形滞后）、**2–6 个行星轮均布分流**（单齿接触应力低、可硬化精磨）、**损耗路径短**（单级 3:1–10:1 仅一次啮合）、**惯量集中于低速比两侧**。

| 传动类型 | 典型单件/级数传动比 | 回差典型区间 | 正向额定效率 | 反驱能力与机理特征 |
|---|---:|---:|---:|---|
| **标准行星（1–2 级）** | 3–10（单级）/ 9–100（两级） | 精密级 ≤3 角分（微型 6–8 mm 可达 36–180 角分，见[灵巧手传动](./dexterous-hand-joint-transmission-selection.md)） | **95%–97%**（单级；微型多级连乘骤降） | **最好**：刚性滚动啮合、短路径、正反效率对称高 |
| **3K 复合行星（如 Bilateral Drive Gear）** | 约 `96.2:1`（Wolfrom 构型） | 需依赖齿廓修形与预紧控制 | **约 89.0%** | **高比高反驱先例**：Fujimoto 团队实测反驱效率 **85.3%**、反驱起动阻力矩 **0.020 N·m** |
| **谐波（Strain-Wave）** | 50–320（微型 30–160） | **≤1 角分** | 70%–90%（轻载骤降） | **次之**：小比（如 30:1）尚可反驱；高比叠加变形滞后与波发生器摩擦，强反驱有损柔轮风险 |
| **RV（行星+摆线）** | 30–260 | **≤1 角分** | 85%–92% | **极低 / 近自锁**：多齿接触高刚性，摩擦副多、重量大 |
| **摆线针轮** | 11–87 | 1–3 角分 | 90%–94% | **极低 / 近自锁**：抗冲击强，但偏刚性定位 |

> **关键产业注记（纠正原文）**：Schaeffler 在 **CES 2026** 发布的人形量产两级行星齿轮执行器（覆盖 `60–250 N·m`）**并非**以“低反驱性”为卖点；恰恰相反，其官方发布针对传统执行器反驱受限的痛点，**明确以平滑可反驱（smooth back-driving）与力矩透明度作为核心优势**。

## 工程实践

### 1. 电流估力的完整动力学边界

原文给出的准静态正驱简化式 `T_est = N × Kt × I − T_friction` 只适合低速稳态粗估。用于阻抗控制或碰撞检测时，必须补全方向与惯量项：

$$
\tau_{\text{ext}} \approx \eta_{\text{dir}} N K_t i_q - N^2 J_{\text{rotor}} \ddot{\theta}_{\text{out}} - \tau_f(\dot{\theta}_{\text{out}}, T_{\text{temp}}, |\tau|)
$$

- **正向驱动 vs 反向驱动**：反驱时外部力矩必须先抵消摩擦与反射惯量才能驱动转子产生电流响应，摩擦项符号随相对运动方向翻转。
- **标定要点**：台架须同步测相电流、磁编转角、温升与独立输出扭矩计，分别拟合静/库仑/粘滞摩擦（见[关节摩擦模型](./joint-friction-models.md)）及磁饱和下的 $K_t(i_q)$。

### 2. 人形与协作关节混搭选型矩阵

工程主流并非“全站 QDD”，而是在 $N^2$ 曲线上按关节工况选点：

| 关节部位 | 首选传动倾向 | 反驱优先级 | 核心权衡 |
|---|---|---|---|
| **下肢主动态关节（髋/膝/踝）** | 低速比行星 / QDD（或重型[行星滚柱丝杠](./planetary-roller-screw-humanoid-leg-actuation.md)配连杆） | 高（抗冲击 + 落地卸力 + 摔倒复位） | 需承受大峰流与悬停铜损发热；热预算常先于峰值转矩触顶 |
| **肩 / 肘中等扭矩关节** | 两级行星 / QDD 或小规格谐波 / 摆线 | 中–高（视交互与载荷要求） | 若放宽回差至 ~3 角分且配双编码器，行星性价比与抗冲击占优 |
| **腕部 / 精密末梢定位关节** | 谐波减速器（配关节力矩传感或腕部 F/T） | 低–中 | 载荷小、精度与体积敏感，谐波零背隙不可替代 |
| **灵巧手微型关节** | 见[灵巧手传动选型](./dexterous-hand-joint-transmission-selection.md) | 视控制哲学而定 | `<10 mm` 多级行星效率骤降至 48%–81%、背隙可达 36–180 角分，不可套用工业大规格数据 |

### 3. 采购与设计的三条实操判据 + 台架验证

1. **先查减速比与目标工况匹配**：判断是否处于反驱可行区间（典型商业 QDD 为 `5:1–20:1`），同时核算连续 $\tau_{\text{rms}}$ 发热与无自锁断电保载需求。
2. **要求厂商给出实测反驱指标**：包括绕组开路条件下的静态反驱启动力矩 $T_{\text{backdrive}}$、低速反拖转矩曲线、正反两向效率（含轻载点）与温升前后漂移，而非只报额定正向效率。
3. **锁定力反馈来源与安全边界**：电流估力（省去独立力矩传感但受摩擦/温漂限制）vs 关节力矩传感器 / 腕部 F/T；若垂直轴需断电不坠落，**必须**配置外部抱闸而非赌“低反驱性”。

## 局限与风险

### 物理与工程代价

- **反驱性与自锁不可兼得**：高反驱关节必须持续通电产生保持力矩，悬停与静载姿态下的 $I^2 R$ 铜损发热与续航损耗是真实硬成本。
- **电机端增重与扭矩密度下降**：低减速比迫使无框力矩电机向大直径扁平结构发展，模组整体单位质量扭矩常劣于高比谐波或行星滚柱丝杠方案。
- **多级行星背隙累积**：需配合精密磨齿、消隙设计或双编码器软件补偿，且不可把“工业中大规格行星数据”外推至毫米级微型行星。
- **电流估力精度上限**：仅靠电流环无法完全分离未建模齿轮啮合脉动、低温油脂黏滑与温漂，高精度装配仍需关节力矩传感或腕部 F/T。

### 原文（Zane Hub #435）核心勘误清单

| 原文条目 | 勘误与核对结果 |
|---|---|
| `T_friction,output ≈ T_friction,motor / (N × η_fwd)` | **公式倒置**：应为**乘以** $N$（反驱门槛 $\approx (N/\eta_{\text{bwd}})T_{f,m}+T_{f,\text{out}}$），否则量纲趋势完全相反。 |
| `GB/T 41400-2022`《机器人用精密行星齿轮减速器》 | **张冠李戴**：`GB/T 41400-2022` 为《信息安全技术 工业控制系统信息安全防护能力成熟度模型》（2026 年修订为网络安全标准）。通用工业行星常用 `GB/T 32798-2016`、`JB/T 12230/12231-2015`。 |
| `GB/T 30819-2014` 与 `GB/T 37718-2019` | **版本过期/标题错配**：`GB/T 30819-2024` 已于 2025-04-01 实施替代 2014 版；`GB/T 37718-2019` 官方名为《机器人用精密**行星摆线**减速器》（`GB/T 37718-2026` 已于 2026-11-30 发布、定于 2027-06-01 实施）；《机器人用精密**摆线针轮**减速器》对应 `GB/T 37165-2018`。 |
| Schaeffler CES 2026 执行器“卖点为低反驱性” | **事实反转**：官方新闻与报道明确强调该两级行星执行器（60–250 N·m）的核心卖点是**平滑可反驱（smooth back-driving）**与力矩透明度。 |
| MIT Cheetah“仅凭电机电流将静态接触力分辨到 `0.25 N`” | **指标归因错误**：在 Wensing et al.（*IEEE T-RO* 2017）中，`0.25 N` 是试验台架基准 **ATI Delta 六维力传感器（SI-660-60）z 轴分辨率**；同时文中 `103.7 Hz`（开环系统/模态带宽）与 StarlETH SEA `9 Hz`（闭环 LQR 带宽，对应自然频率约 13.5 Hz）口径不同，不宜直接等量相除。 |
| Unitree G1 髋膝肩肘均“约 15:1 两级行星” | **粗略近似**：公开拆解报告显示 G1 大负载两级行星关节（如膝部）实测总速比约 `20.58:1–22.5:1`，各部位与版本存在差异。 |
| 自消隙 3K“25 N·m / 反驱 1 N·m / 效率 82%–87%” | **未匹配单品规格**：学术标杆 Bilateral Drive Gear（Matsuki et al., 2019，96.2:1）实测正驱效率 `89.0%`、反驱效率 `85.3%`、反驱起动阻力矩 `0.020 N·m`。 |
| “谐波摩擦达额定 30%–40%”“力矩传感占成本三成” | **缺工况/出处**：Harmonic Drive 额定效率约 75%–90%，轻载时固定损耗占比剧增导致效率骤降；“三成”成本占比无统一公开拆解证实。 |

## 关联页面

- [机器人关节方案选型](./robot-joint-scheme-selection.md) — 旋转/直线/力控三条线的整机选型总框架
- [Actuator 102 · 03：减速与反射惯量](../overview/humanoid-actuator-102-gear-reflected-inertia.md) — $N^2$ 惯量陷阱与透明性光谱
- [执行器驱动链选型闭环](../overview/hub-actuator-drive-chain.md) — EDA → FOC → 执行器建模 → 总线闭环与反驱透明度取舍
- [接触力旋量闭环](../overview/hub-contact-force-control.md) — 关节反驱性与电流/力矩反馈对接触力控闭环下限的约束
- [谐波减速器效率计算](./harmonic-reducer-efficiency.md) — 谐波轻载损耗模型与 `GB/T 30819-2024` 核验
- [关节模组减速器的难度拆解](./joint-module-reducer-difficulty.md) — 谐波/RV/行星制造工艺与批量一致性三层难点
- [人形膝/腿主承力链为何通常避开谐波减速器](./humanoid-knee-harmonic-drive-limits.md) — 冲击载荷谱与替代路线
- [灵巧手关节传动与微型减速结构选型](./dexterous-hand-joint-transmission-selection.md) — 毫米级微型行星实测效率/背隙边界
- [关节摩擦模型](./joint-friction-models.md) — 静/库仑/粘滞摩擦建模与标定
- [行星关节模组的机械臂在力控上会有什么问题吗？](../entities/planetary-joint-force-control-zane-hub.md) — 同作者行星关节力控误差拆解
- [Katz 2018 · Mini Cheetah 低成本模块化 QDD 执行器](../entities/paper-low-cost-modular-actuator-katz.md) — `6:1` 单级行星开源驱动/固件参考
- [Unitree G1](../entities/unitree-g1.md) — 两级行星低速比量产人形平台
- [人形整机硬件设计纵深路线](../../roadmap/depth-humanoid-hardware-design.md) — Stage 1 构型与传动布局
- [力矩控制电机设计纵深路线](../../roadmap/depth-torque-motor-design.md) — Stage 1 执行器架构选型

## 参考来源

- [Zane Hub《为什么行星关节模组反驱性最好？》来源归档（含逐项核验与勘误）](../../sources/blogs/wechat_zanehub_planetary_joint_backdrivability_2026-12-31.md)
- [Katz 2018 MIT S.M. Thesis 来源归档](../../sources/papers/low_cost_modular_actuator_katz_mit_2018.md) — `6:1` 单级行星与电流力矩控制实测
- Wensing, P. M., Wang, A., Seok, S., Otten, D., Lang, J., & Kim, S. (2017). *Proprioceptive Actuator Design in the MIT Cheetah: Impact Mitigation and High-Bandwidth Physical Interaction for Dynamic Legged Robots*. *IEEE Transactions on Robotics*, 33(3), 509–522. DOI: [`10.1109/TRO.2016.2640183`](https://doi.org/10.1109/TRO.2016.2640183) · [MIT DSpace](https://hdl.handle.net/1721.1/119863)（注：全文 PDF 下载遇 WAF，本文核对依赖索引摘要与片段）
- Matsuki, H., Nagano, K., & Fujimoto, Y. (2019). *Bilateral Drive Gear—A Highly Backdrivable Reduction Gearbox for Robotic Actuators*. *IEEE/ASME Transactions on Mechatronics*, 24(6), 2661–2673.（3K 复合行星 `96.2:1` 实测效率与反驱起动阻力矩）
- [Harmonic Drive 官方技术文档](https://www.harmonicdrive.net/) — 区分启动力矩、反驱启动力矩、空载运行力矩及非自锁特性
- 全国标准信息公共服务平台（`openstd.samr.gov.cn`）标准编号索引（核对 `GB/T 30819-2024`、`GB/T 37718-2019/2026`、`GB/T 37165-2018`、`GB/T 41400-2022/2026`）

## 推荐继续阅读

- [Katz 2018 · A Low Cost Modular Actuator for Dynamic Robots（实体页）](../entities/paper-low-cost-modular-actuator-katz.md) — 查看完整 6:1 行星台架参数、热阻与开源驱动/固件入口
- [开源 QDD 执行器项目对比](../comparisons/open-source-qdd-actuator-projects.md) — 从 SimpleFOC / moteus 到 ODRI 的实践阶梯
