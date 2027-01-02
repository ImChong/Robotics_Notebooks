---
type: entity
project_id: bioinspired-leg-electrical-impedance
title: "Bio-Inspired Robotic Leg with Electrically Tunable Mechanical Impedance for Sub-Millisecond Perturbation Response"
doi: "10.1002/advs.79292"
project: https://tsfk.me/publication/advs_2026_fukushima/
code: https://doi.org/10.17617/3.KLAUSG
tags: [paper, legged-robots, impedance-control, soft-robotics, electrostatic-actuator, max-planck, omron-sinic-x, colorado-boulder]
institutions: [max-planck, omron-sinic-x, colorado-boulder]
authors: ["Toshihiko Fukushima", "Steven L. Zhang", "Mustafa Orhon", "Johannes R. Walter", "Yasunori Toshimitsu", "Andrew K. Schulz", "Christoph Keplinger"]
status: draft
updated: 2027-01-02
summary: "Peano-HASEL 软静电肌肉耦合电路与单自由度仿生腿，通过电调物理机械阻抗响应落地扰动。作者报告 0.1–0.2 ms 调制；主动调制对比固定低电压峰值地反力降低 26%、耗散能增加约 120%。公开 MIT 固件已核验，补充材料待核。"
original:
  - ../../sources/papers/bioinspired_leg_electrical_impedance_advs_79292.md
sources:
  - ../../sources/papers/bioinspired_leg_electrical_impedance_advs_79292.md
  - ../../sources/repos/emleg-impedance-controller-edmond.md
related:
  - ../concepts/impedance-control.md
  - ./paper-retone.md
  - ../concepts/implicit-explicit-actuator-modeling.md
  - ../methods/mit-joint-impedance-mode-tuning.md
  - ../methods/tactile-impedance-control.md
---

# Electrically Tunable Mechanical Impedance｜亚毫秒电调机械阻抗仿生腿

[正式论文](https://doi.org/10.1002/advs.79292) · [开放固件](https://doi.org/10.17617/3.KLAUSG) · [作者主页](https://tsfk.me/publication/advs_2026_fukushima/)

## 一句话定义

通过电路与软静电人工肌肉之间的机电耦合，直接改变腿的物理刚度及能量耗散，而不是仅依靠高层软件合成虚拟弹簧阻尼。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| HASEL | Hydraulically Amplified Self-healing Electrostatic | 液压放大自愈静电执行器 |
| RLC | Resistor–Inductor–Capacitor | 电阻、电感、电容电路 |
| GRF | Ground Reaction Force | 地面反力 |
| FSM | Finite-State Machine | 有限状态机 |

## 核心信息

| 项目 | 内容 |
|---|---|
| 机构 | 马克斯·普朗克智能系统研究所、欧姆龙 SINIC X、科罗拉多大学博尔德分校 |
| 发表 | Advanced Science 2026-12-16, e79292 |
| 硬件 | 软静电肌肉、近垂直足端轨迹的四杆机构、单自由度台架；力台及线性编码器 |
| 开放 | Edmond V1 实际公开 MIT 固件，论文 CC BY 4.0；未确认原始数据及 CAD |
| 阅读边界 | 正文已通读，补充 PDF 及影片无法取得，保留草稿 |

## 为什么重要

传统电磁关节的控制增益改变的是软件闭环所呈现的阻抗；这个工作把一部分反应直接交给执行器材料和电路。对足式机器人来说，落地时的冲击响应与稳定整机步态是两个时间尺度：这项工作仅验证前者，不代表全身控制已经以 5–10 kHz 运行。

## 核心机制

机械质量-弹簧-阻尼与电路存在形式类比；软执行器既能通过静电作用产生力又可被外力反驱，使电容随位移变化。串联电容改变执行器电压随位移的关系，串联电阻通过电流动态压降参与能量耗散。具体刚度由非线性力-位移曲线决定，阻尼不等于单一电阻数值。高阻高频存在耗散回落。

```mermaid
flowchart TD
    A["导轨单腿与地面接触"] --> B["力台与编码器"]
    B --> C["低层 MCU 本地控制"]
    C --> D["切换电路电气状态"]
    D --> E["Peano-HASEL 机电耦合"]
    E --> F["四杆机构腿部物理阻抗"]
    F --> A
    B --> G["最大压缩阶段识别"]
    G --> C
```

图6 的三阶段思想：落地前低阻抗、触地后较高刚度或耗散、最大压缩后切回另一状态。评价力-位移工作回线，而不仅看指令频率。本文是机制与实验结果的归纳，不提供高压设备接线或复现操作指引。

## 源码运行时序图

依据 Edmond V1 实际公开的 STM32G474RE / FreeRTOS 归档：

```mermaid
sequenceDiagram
    participant T as TIM8 ADC DMA
    participant A as APP_ADC_Task_Handler
    participant E as APP_AS5311_Task
    participant F as APP_CTRL_Handler
    participant Z as ZC_Simple_Update
    participant O as DAC and RESARRAY API
    T->>A: SIG_ADC_DMA_CMPLT
    A->>F: SIG_NEW_FORCE_DATA
    F->>A: APP_ADC_GetForceInstant
    F->>E: 读取最近的位置与速度
    F->>Z: 触发后更新过零检测
    Z-->>F: crossing 或 timeout
    F->>O: 根据已配置阶段切换
```

固件 TIM7/TIM8 的定时器参数给出名义 10 kHz；编码器任务 `AS5311_COMPUTE_INTERVAL=5`，每五次轮询才执行位置速度计算，故名义新估计为 2 kHz。任务信号、调度、转换、通信和开关延迟须分别测量；代码不能证明 end-to-end 机械响应的最坏值。超时分支记录最大压缩但不是正常 crossing 切换事件。

## 评测与结果

| 作者实验 | 结果 | 条件 |
|---|---|---|
| 刚度与压缩 | 最大体压缩比 26.6±0.1%→21.4±0.1% | 各 n=5，固定电压对照 |
| 首次反弹耗散 | 81.0±0.7→85.6±1.2 mJ | 各 n=6；不同串联电阻，之后趋平 |
| 主动调制 | 峰值 GRF 10.7±0.1→7.9±0.1 N；耗散 47.9±0.8→107.2±1.9 mJ | 固定关闭 n=7 vs 主动 n=9，重算相对变化 −26.17% / +123.80% |
| 调制延迟 | 0.1–0.2 ms | 论文定义为检测至开关指令及电路输出；不是整个高层控制链或机器人停稳时长 |
| 脆弱表面 | 破损薯片平均 3.0±0.0→0.8±1.2 | 固定 n=3 vs 主动 n=5；并非每次零损伤 |

## 对比

传统关节阻抗可通过软件调整位置/速度误差增益；本论文改变执行器物理力响应。两者对比必须统一任务、负载与计时条件。

## 结论

物理执行器的机电耦合提供了不同于电磁伺服虚拟增益的快速局部阻抗调制路径，但整机移动、负载和长时间稳定性证据还不足。

- 分开测量检测、开关输出、力响应、力峰值及整机停稳。
- 比较冲击峰值、机械能耗散和末态，而不是仅凭 10 kHz 计算频率。
- 根据实际频率和接触域辨识有效阻抗，不能假设阻值与阻尼永久线性。
- 在多自由度移动机器人上验证功率、质量、疲劳及高压安全后才可外推。

## 工程实践

已下载并核对官方公开固件 ZIP 的 MD5 / SHA256。GCC 单独编译原始 `zc_simple.c` 并通过合成过零、deadtime、timeout、时间戳回绕、事件一次性断言；未构建完整 STM32 firmware 或运行真机。公开归档文件列表仅固件，未见独立原始实验测量数据。与 [ReTone](./paper-retone.md) 的冻结运动跟踪器下软件阻抗适配是不同硬件路线。

## 局限与风险

- 单自由度导轨台架与台式高压放大器，不是完整人形或四足机器人。
- 论文正文已读；补充 PDF、S1–S10 图、Table S1、视频无法从可用入口取回，保留草稿，不补猜测试条件。
- 论文作者披露相关专利和商业利益；固件 MIT 不等于硬件专利自由使用。
- 真实高压装置需要专业绝缘及安全验证；逻辑测试不证明有效机械带宽、响应延迟或系统安全。

## 关联页面

- [阻抗控制](../concepts/impedance-control.md)
- [ReTone](./paper-retone.md)
- [Implicit/Explicit 执行器建模](../concepts/implicit-explicit-actuator-modeling.md)
- [MIT 关节阻抗模式调参](../methods/mit-joint-impedance-mode-tuning.md)
- [触觉阻抗控制](../methods/tactile-impedance-control.md)
- [人形机器人硬件设计纵深路线](../../roadmap/depth-humanoid-hardware-design.md)

## 推荐继续阅读

- [2024 年 Electrohydraulic Musculoskeletal Robotic Leg](https://doi.org/10.1038/s41467-024-51568-3)

## 参考来源

- [正式论文归档](../../sources/papers/bioinspired_leg_electrical_impedance_advs_79292.md)
- [Edmond 固件归档](../../sources/repos/emleg-impedance-controller-edmond.md)
