---
type: concept
tags: [hardware, mechanical-design, structural-dynamics, dynamic-stiffness, vibration, damping, machining, servo-control, robotics]
status: complete
updated: 2026-12-24
related:
  - ./robot-structural-static-stiffness-deformation-check.md
  - ./robot-structural-modal-analysis.md
  - ./humanoid-mechanical-layout-design.md
  - ./humanoid-knee-harmonic-drive-limits.md
  - ./robot-joint-bearing-selection.md
  - ./contact-force-loop-bandwidth.md
  - ./system-identification.md
  - ../../roadmap/depth-humanoid-hardware-design.md
original:
  - ../../sources/blogs/wechat_zanehub_robot_dynamic_stiffness_2026-12-24.md
sources:
  - ../../sources/blogs/wechat_zanehub_robot_dynamic_stiffness_2026-12-24.md
summary: "机器人动刚度是随激励频率变化的复数抵抗能力 K_d(ω) = k − mω² + jcω，由关节传动、连杆结构、阻尼、位姿雅可比、伺服控制与负载/地基六环共同决定；低频靠刚度与伺服、共振区靠阻尼、切削颤振须同时防再生与模态耦合。已核正原文伺服刚度式与口径简化。"
---

# 机器人动刚度（Robot Dynamic Stiffness）

## 一句话定义

**机器人动刚度**是机器人末端在简谐或动态外力激励下抵抗动态位移的频域复数能力 $K_d(\omega) = F(\omega)/X(\omega) = 1/H(\omega)$，由静刚度 $k$、等效质量 $m$ 与阻尼 $c$ 按频率加权组成，并随位姿、传动柔顺与伺服状态显著变化。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| FRF | Frequency Response Function | 频响函数，响应与激励的复比；位移域柔度 FRF 为动刚度的倒数 |
| SDOF | Single Degree of Freedom | 单自由度振动模型，用于建立复动刚度与共振放大直觉 |
| RV | Rotor Vector | Nabtesco 精密两级摆线减速器系列名称 |
| TCP | Tool Center Point | 工具中心点，切削与高动态工艺的动刚度评估基准点 |
| TMD | Tuned Mass Damper | 调谐质量阻尼器，用于抑制特定低阶共振峰的附加阻尼手段 |
| PolyMAX | Polyreference Least-Squares Complex Frequency-Domain | 工业常用频域多参考最小二乘模态参数识别算法 |
| Q | Quality factor | 品质因数，$Q=1/(2\zeta)$，表征共振区振动放大倍数 |

## 为什么重要

- **静刚度合格不代表能做精加工**：工业机器人末端静刚度常为 $0.1\text{–}1\ \mathrm{N/\mu m}$（约 $10^5\text{–}10^6\ \mathrm{N/m}$），而传统数控机床主轴系统常在 $50\text{–}100\ \mathrm{N/\mu m}$（约 $5\times 10^7\text{–}10^8\ \mathrm{N/m}$），相差约两个数量级；进入铣削、打磨后常出现啸叫、振纹和刀具寿命骤降。
- **共振放大放大低阻尼短板**：机器人主导模态阻尼比常仅在 $0.01\text{–}0.03$ 量级，按 $Q=1/(2\zeta)$ 计，$\zeta=0.02$ 时共振区位移放大约 **25 倍**。
- **动刚度与控制带宽相互约束**：结构柔顺和传动谐振限制了伺服位置/力控增益上限，见[接触力环带宽](./contact-force-loop-bandwidth.md)与[结构模态分析](./robot-structural-modal-analysis.md)。
- **互补关系**：[结构静刚度与末端变形预算](./robot-structural-static-stiffness-deformation-check.md)管缓变载荷下的静态偏移，[结构模态分析](./robot-structural-modal-analysis.md)管固有频率/振型/阻尼辨识，本页把**六大影响因素、伺服串联关系与切削稳定性判据**串成统一归因链。

## 核心原理

### 1. 复动刚度与三个频段

对于单自由度粘性阻尼系统 $m\ddot{x} + c\dot{x} + kx = F e^{j\omega t}$，复动刚度及其幅值为：

$$
K_d(\omega) = k - m\omega^2 + jc\omega, \qquad
|K_d(\omega)| = \sqrt{(k - m\omega^2)^2 + (c\omega)^2}, \qquad
H(\omega) = \frac{X(\omega)}{F(\omega)} = \frac{1}{K_d(\omega)}.
$$

| 频段 | 主导项 | 物理含义 | 主要改善杠杆 |
|------|--------|----------|--------------|
| $\omega \ll \omega_n$ | $K_d \approx k$ | 退化为静刚度 | 关节传动选型、预紧、低频伺服增益 |
| $\omega \approx \omega_n$ | $K_d \approx jc\omega_n$ | 弹性项与惯性项抵消，幅值由阻尼决定 | 结构/结合面/主动/调谐质量阻尼（阻尼对静刚度无贡献） |
| $\omega \gg \omega_n$ | $K_d \approx -m\omega^2$ | 惯性项主导，幅值随频率平方增长 | 工艺避频、控制滤波器防高频激振 |

> 位移响应幅值严格峰值位于 $\omega_n\sqrt{1-2\zeta^2}$，小阻尼下与 $\omega_n$ 几乎重合，共振放大倍数近似 $Q = 1/(2\zeta)$。

### 2. 影响动刚度的六个物理环节

1. **关节传动刚度（低阶短板）**：串联六轴机器人低阶模态与整机柔度常主要由减速器与轴承贡献。
   - **谐波减速器**：靠薄壁柔轮弹性变形啮合，传动比高、理论零齿隙（backlash）；但官方技术资料明确其**扭矩-转角曲线呈非线性且有迟滞环（hysteresis loss）**，通常分段标定 $K_1/K_2/K_3$ 三段刚度。
   - **RV 减速器**：行星前级 + 摆线针轮后级两级传动，Nabtesco 官方标称回差与失动量（lost motion）均小于 $1\ \mathrm{arcmin}$，刚度随结构呈近似线性且具备最高达 $5\times$ 额定扭矩的急停冲击承载能力。文章称「RV 扭转刚度约为同规格谐波 2 倍」未指定对比口径与负载区间，**选型须核对具体型号的官方刚度曲线**。
   - **轴承与预紧**：交叉滚子/圆锥滚子轴承预紧不足则接触刚度下降，过大则摩擦发热与寿命衰减；见[关节轴承选型](./robot-joint-bearing-selection.md)与[膝侧避开谐波判据](./humanoid-knee-harmonic-drive-limits.md)。

2. **连杆结构与材料（高负载/大臂展二次项）**：等截面理想悬臂梁挠度 $\delta = FL^3/(3EI)$，固有频率 $f_n \propto \sqrt{k/m}$。
   - **几何优先**：挠度随臂长三次方增长，截面惯性矩 $I$ 随截面高度三次方增长，增高减薄的箱式/拱形截面优于单纯加宽。
   - **比刚度**：钢（$E\approx 210\ \mathrm{GPa},\ \rho\approx 7.85\ \mathrm{g/cm^3}$）与铝（$E\approx 70\ \mathrm{GPa},\ \rho\approx 2.70\ \mathrm{g/cm^3}$）的 $E/\rho$ 接近（$26.8$ vs $25.9$）；换铝减重需补偿截面尺寸。碳纤维复合材料兼顾高比刚度与更高内阻尼。
   - **走线开孔与装配老化**：开孔削弱截面，线缆惯性抖动也是激励源；螺栓松动与磨损导致长期刚度衰减。

3. **阻尼（共振区决定者）**：分散于材料内阻尼（金属占比小）、结合面阻尼（螺栓、齿面、滚道接触，对预紧高度敏感）、传动/摩擦阻尼（随温升与磨损漂移）以及附加阻尼（粘弹性约束层、主动阻尼、TMD）。
   - *口径核对*：原文将机器人阻尼比 `0.01–0.03` 与「机床铸铁+滑动导轨 `0.05–0.1`」对比；但不同机床构型差异较大（滚动导轨机床与铸铁材料本身阻尼比常仅 `0.01–0.05`），**不应将 `0.05–0.1` 视为所有机床的通用基准**。

4. **位姿与构型（雅可比敏感度）**：末端刚度是位姿的函数，全伸展时力臂最长、一阶模态频率显著下移，左/右肩与肘翻转等构型分支会改变传力链。
   - 对于**方阵且可逆**的 $J$（$6\times 6$ 非奇异位姿）且忽略连杆/结合面柔度与几何刚度时，可写 $K_x = (J K_q^{-1} J^\top)^{-1} = J^{-\top} K_q J^{-1}$。
   - 对冗余机械臂或近奇异位姿，应先求柔度矩阵 $C_x = J K_q^{-1} J^\top$，再评估目标方向柔度 $u^\top C_x u$（与[静刚度页](./robot-structural-static-stiffness-deformation-check.md)口径一致）。

5. **伺服控制的等效刚度贡献（含原文公式勘误）**：
   - *原文勘误*：Zane Hub #428 写作 `K_servo ≈ K_p · K_t · (1/e)`。**该式量纲与符号有误**：若 $e$ 表示位置误差，比例位置环+电流环输出力矩为 $\tau = K_p K_t e$（假设 $K_p$ 单位为 $\mathrm{A/rad}$），故电机轴低频等效伺服刚度应为：
     $$
     K_{\mathrm{servo,motor}} = \frac{\partial \tau}{\partial e} \approx K_p K_t.
     $$
   - **串并联拓扑**：经减速比 $N$ 折算到输出端的电机侧伺服刚度（$N^2 K_{\mathrm{servo,motor}}$）与减速器/传动柔度、连杆/结合面柔度按**柔度相加（串联）**：
     $$
     \frac{1}{K_{\mathrm{total}}} = \frac{1}{N^2 K_{\mathrm{servo,motor}}} + \frac{1}{K_{\mathrm{trans}}} + \frac{1}{K_{\mathrm{struct}}}.
     $$
   - **半闭环限制与频带衰减**：中高频受电流环带宽、采样周期与编码器分辨率限制，伺服等效刚度趋近零；若仅用电机侧编码器（半闭环），伺服环**看不到减速器之后的扭转变形**，盲目增大增益反而激发两惯量谐振/反谐振并侵蚀稳定裕度。因此测试必须固定并记录伺服使能状态。

6. **末端负载、工具与安装条件**：$f_n = \frac{1}{2\pi}\sqrt{k/m}$，电主轴/夹具质量、工具悬伸、平面法兰连接以及地基固定（地脚螺栓 vs 调平放置 / 立柱 / 导轨）均串联进入整机柔度链。

## 流程总览

```mermaid
flowchart TB
  subgraph factors["六类物理影响环节"]
    J["关节传动与预紧<br/>(谐波/RV/轴承)"]
    L["连杆结构与材料<br/>(L³ 挠度 / E/ρ / 开孔)"]
    D["阻尼来源<br/>(结合面/摩擦/附加阻尼)"]
    P["位姿与构型<br/>(雅可比映射 C_x)"]
    S["伺服闭环等效刚度<br/>(低频串联 / 谐振限制)"]
    B["负载·悬伸·法兰·地基<br/>(边界柔度串联)"]
  end

  factors --> KD["末端复动刚度 K_d(ω)<br/>= 1 / G(jω)"]
  KD --> TEST["锁定典型位姿与伺服使能<br/>锤击法测 accelerance H_a(ω)"]
  TEST --> ID["频域转位移导纳 -H_a/ω²<br/>PolyMAX/峰值拾取识别 fn, ζ"]
  ID --> SLB["评估稳定性边界<br/>(再生颤振 + 模态耦合)"]
  SLB --> OPT["按代价排序优化<br/>位姿 → 工艺 → 传动 → 阻尼 → 伺服"]
  OPT -.->|大修/工况变化复测| TEST
```

## 工程实践

### 锤击试验与切削稳定性评估

1. **锁定位姿与伺服状态**：示教固定位姿并保持伺服使能，禁止抱闸松弛或断电测量（否则测得的是「关机刚度」）。
2. **多次平均与加窗**：工程常取至少 5 次有效锤击平均，施加指数窗抑制泄漏（忌双击）。
3. **检查相干性**：关注结构模态频段内的相干函数（工程经验常要求 $\gamma^2 > 0.9$，非 ISO 7626-5 强制阈值）。
4. **控制传感器质量负载**：轻量工具或高频模态下，加速度计附加质量会拉低测得固有频率（工程经验常按工具/刀具系统质量 `3%` 作为需评估补偿的参考门槛）。
5. **模态识别与 FRF 域转换**：单模态分离良好时可用峰值拾取，多模态耦合宜用 PolyMAX。注意锤击加速度计测得的是加速度频响（accelerance / inertance）$H_a(\omega) = A(\omega)/F(\omega)$，转位移导纳（receptance）须按：
   $$
   G(j\omega) = \frac{X(\omega)}{F(\omega)} = \frac{H_a(\omega)}{(j\omega)^2} = -\frac{H_a(\omega)}{\omega^2},
   $$
   并警惕极低频处的传感器噪声放大。
6. **颤振稳定性边界（边界提示）**：正交切削单自由度**再生颤振**近似临界轴向切深为（要求 $\operatorname{Re}[G(j\omega_c)] < 0$）：
   $$
   a_{\lim} = -\frac{1}{2 K_s \operatorname{Re}[G(j\omega_c)]}.
   $$
   但 Pan et al. (2006) 指出，对于典型低刚度（$\sim 10^6\ \mathrm{N/m}$）工业机器人铣削，**模态耦合颤振（mode-coupling chatter）**往往是比再生颤振更关键的失稳机制，单靠单自由度再生叶瓣图可能高估稳定切深。

### 五条改善路径（按工程代价由低到高）

| 优先级 | 路径 | 针对因素 | 典型措施 | 主要生效频段 |
|--------|------|----------|----------|--------------|
| 1 | 位姿优化 | 构型依赖 | 刚度导向姿态规划，避开大臂展与近奇异区 | 全频段 |
| 2 | 工艺参数 | 共振激励 | 依据实测 FRF / 叶瓣图选转速与切深，避开低刚度模态 | 中高频 |
| 3 | 传动选型 | 关节刚度 | 重载主关节选 RV、受控预紧，必要时并联/混联构型 | 低频 |
| 4 | 阻尼增强 | 共振峰值 | 粘弹性约束层、主动阻尼、TMD | 共振区 |
| 5 | 控制整定 | 伺服刚度 | 增益重整、谐振抑制滤波、加速度反馈/扰动观测器 | 低中频 |

**交付记录底线**：任何动刚度报告必须同时记录**位姿（关节角/构型分支）**、**工具悬伸与负载**、**伺服使能与增益状态**以及**安装边界**；缺少这些条件的结果不可复现。建议将关键位姿低阶模态频率纳入设备档案并在大修后复测。

## 局限与风险

- **来源与验证边界**：本页主来源为 Zane Hub #428（第三方工程科普文章，含商业推广已剥离），无公开实测数据集与源码；ISO 7626-5:2019 仅核对标准公开范围，未读付费全文。
- **已修正的原文问题**：① 伺服刚度近似式 `K_p K_t (1/e)` 存在量纲/符号错误；② `K_x = (J K_q^{-1} J^T)^{-1}` 未注明方阵可逆与忽略几何刚度前提；③ `H_a(ω) → G(jω)` 省略了 $-1/\omega^2$ 关系与低频噪声风险；④ 临界切深公式未提示工业机器人主导的模态耦合颤振；⑤ RV/谐波刚度倍率与机床阻尼比缺少型号/导轨构型限定。
- **经验阈值非标准条款**：5 次平均、相干 `> 0.9`、`3%` 质量补偿、`10%+` 拓扑减重均为工程经验提示，合同验收须以实测敏感度与对应标准（如 ISO 7626-5）条款为准。
- **线性化假设**：非线性滞回、齿轮背隙、结合面微滑移与时变轨迹刚度都会偏离固定位姿线性 FRF，重载/高速加工需结合多姿态扫测与时域/闭环实切验证。

## 关联页面

- [机器人结构静刚度与末端变形预算](./robot-structural-static-stiffness-deformation-check.md) — 姊妹页（Zane Hub #398）：静态变形预算与梁挠度勘误。
- [机器人结构模态分析](./robot-structural-modal-analysis.md) — 姊妹页：固有频率、振型、阻尼比识别、MAC 与 ISO 7626 对照。
- [人形整机机械布局设计](./humanoid-mechanical-layout-design.md) — L4 阶段将动刚度/模态与静强度、公差并列为独立判据。
- [人形膝/腿主承力链为何通常避开谐波减速器](./humanoid-knee-harmonic-drive-limits.md) — 关节传动柔顺与冲击寿命取舍。
- [机器人关节轴承选型](./robot-joint-bearing-selection.md) — 轴承预紧、接触刚度与寿命发热权衡。
- [接触力环带宽](./contact-force-loop-bandwidth.md) — 结构低阶模态如何钳制可用力控带宽。
- [系统辨识](./system-identification.md) — 将 FRF / 模态参数回标至仿真与控制模型。
- [人形整机硬件设计纵深路线 Stage 2](../../roadmap/depth-humanoid-hardware-design.md) — 结构详设与验证在整机硬件路径中的位置。

## 参考来源

- [Zane Hub #428：机器人动刚度有哪些影响因素？（仓库归档与一手核对）](../../sources/blogs/wechat_zanehub_robot_dynamic_stiffness_2026-12-24.md) — 2026-12-24 原文通读与勘误。
- [原微信文章](https://mp.weixin.qq.com/s/jl4WvBJZV1YkwXDft1dXOg) — 微信公众号 Zane Hub（Zane Zhang），第 428 篇原创。
- Pan, Z., Zhang, H., Zhu, Z., & Wang, J. (2006). *Chatter analysis of robotic machining process*. Journal of Materials Processing Technology, 173(3), 301–309. [DOI: 10.1016/j.jmatprotec.2005.11.033](https://doi.org/10.1016/j.jmatprotec.2005.11.033) — 机器人低刚度（$\sim 10^6\ \mathrm{N/m}$）与模态耦合颤振一手文献。
- Altintas, Y. (2012). *Manufacturing Automation: Metal Cutting Mechanics, Machine Tool Vibrations, and CNC Design* (2nd ed., Cambridge University Press, ISBN 978-1-107-00148-0) — 再生颤振与临界切深理论基准。
- [Harmonic Drive 官方技术门户](https://www.harmonicdrive.net/) — 谐波减速器分段刚度（$K_1/K_2/K_3$）与迟滞损耗定义。
- [Nabtesco Precision 官方门户](https://precision.nabtesco.com/) — RV 减速器回差/失动量（$<1\ \mathrm{arcmin}$）与高刚度/冲击载荷定义。
- [ISO 7626-5:2019 — Impact excitation](https://www.iso.org/standard/70416.html) — 冲击锤击法测定机械导纳标准公开入口（非全文）。

## 推荐继续阅读

- Altintas, Y. (2012), *Manufacturing Automation* (2nd ed., Cambridge University Press) — 切削动力学、FRF 与稳定性叶瓣图经典教材。
- [Pan et al. (2006), Chatter analysis of robotic machining process](https://doi.org/10.1016/j.jmatprotec.2005.11.033) — 理解机器人加工中模态耦合颤振与再生颤振的区别。
- [ISO 7626-5:2019](https://www.iso.org/standard/70416.html) — 工业模态锤击试验规范参考入口。
