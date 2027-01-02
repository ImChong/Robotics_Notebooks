---
type: entity
tags:
  - paper
  - event-camera
  - calibration
  - stereo-vision
  - perception
  - heilbronn
status: complete
updated: 2027-01-02
arxiv: "2608.22965"
code: https://github.com/nhessenthaler/simple-evrgb-cal
venue: "BMVC 2026"
related:
  - ../methods/robot-visual-perception.md
  - ../methods/robot-sensor-integration.md
  - ./paper-microsaccade-inspired-event-camera.md
  - ./paper-sa-2603-06228-low-latency-event-based-object-detection-with.md
  - ./paper-co-calib-multi-fisheye-calibration.md
  - ../queries/robot-perception-stack-selection-loop.md
  - ../overview/open-source-7-papers-system-structure-technology-map.md
original: ../../sources/papers/ranked-health-20261212-180.md
sources:
  - ../../sources/papers/ranked-health-20261212-180.md
  - ../../sources/papers/simple_evrgb_cal_arxiv_2608_22965.md
  - ../../sources/repos/simple-evrgb-cal.md
  - ../../sources/blogs/wechat_embodied_station_7_papers_vla_intent_space_2026-08-26.md
summary: "simple-evrgb-cal（arXiv:2608.22965，海尔布隆应用科学大学，BMVC 2026）：显示器调制混合 ChArUco，无运动、只需粗同步的事件—RGB 立体标定；相对最强运动式参考重投影误差 ↓44%；GUI 工具已开源。"
authors:
  - "Nico Hessenthaler"
  - "Adam T. Müller"
  - "Nicolaj C. Stache"
---

# simple-evrgb-cal：无运动的事件—RGB 标定

**Simplified Cross-Modal Calibration for Heterogeneous Event-RGB Stereo Systems**（[arXiv:2608.22965](https://arxiv.org/abs/2608.22965)，[代码](https://github.com/nhessenthaler/simple-evrgb-cal)）由 **海尔布隆应用科学大学（Heilbronn University of Applied Sciences）** 提出：用消费级显示器在原始与部分混合的 ChArUco 之间切换，让靶标对 RGB 持续可见、对事件相机稳定触发，从而去掉运动、神经网络重建和严格硬件同步。发表于 **BMVC 2026**。

> 署名核对（2027-01-02）：[arXiv:2608.22965v1 作者元数据](https://arxiv.org/abs/2608.22965v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

**异构立体能否规模化，常常卡在标定门槛——一块会「呼吸」的屏幕 ChArUco 比运动重建管线更可重复。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| ChArUco | Chessboard + ArUco | 可部分可见的标定板 |
| EVK | Event Vision Kit | 本文默认 Prophesee 事件相机 |
| RPE | Reprojection Error | 立体重投影误差（像素） |
| E2VID | Events-to-Video | 运动式基线用的事件重建 |

## 为什么重要

- 事件+RGB 要进手眼标定或动态操作，外参不准则下游全漂。
- 运动式方法引入模糊与同步负担；闪烁 LED 方案要专用硬件，blank 帧会让 RGB 丢角点。
- 工具默认 IDS uEye × EVK4，但标定核可换驱动。

## 核心信息

| 项 | 内容 |
|----|------|
| **机构** | 海尔布隆应用科学大学（Heilbronn University of Applied Sciences） |
| **刺激** | \(\alpha\)-混合，15 Hz（30 次切换/秒） |
| **推荐 \(\alpha\)** | 0.6 → 事件检测 100%，立体 RPE **0.38 px** |
| **开源** | **已开源** Apache-2.0，`main.py` GUI |

## 流程总览

```mermaid
flowchart LR
  DISP["显示器：I_p ↔ I_α"]
  RGB[RGB 连续可见]
  EV[事件触发]
  FR[按 RGB 间隔累积事件帧]
  MED[中值去噪]
  CV[OpenCV 内参 + 立体外参]
  DISP --> RGB
  DISP --> EV --> FR --> MED --> CV
  RGB --> CV
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    actor User as 标定员
    participant GUI as main.py
    participant Disp as 预渲染靶标视频
    participant RGB as uEye / 自有 RGB
    participant EV as Prophesee / 自有事件
    participant Cal as src/core/calibration.py
    User->>GUI: 启动 GUI
    GUI->>Disp: 播放混合 ChArUco
    RGB->>Cal: 灰度帧
    EV->>Cal: 粗对齐事件帧 + 中值滤波
    Cal->>Cal: ChArUco 检测 → 内参/外参
    Cal-->>User: 立体变换与重投影误差
```

关键复现路径：按 README 装 uv / OpenEB 后跑 `main.py`；换传感器时保留 `calibration.py`，替换相机接口模块。

## 实验与评测读法

- 相对最强运动式参考（E2Calib + Kalibr）平均 RPE **↓44%**；相对 Plasberg 静态参考 **↓6%**。
- 显示器亮度 ≥20%：角点成功率 >98%；0% 亮度仅 15.3%。
- 20 次重复：两模态角点 100%；平移与 CAD 基线 0.0344 m 一致。
- 视角稳定到约 50°，对角 60° 起失败。
- 手持 OLED 平均误差略优于固定 LCD，方差更大。
- 眼在手案例：部分遮挡下几何测量仍稳。

## 结论

**跨模态标定的产品化路径是降低同步与硬件门槛，而不是把事件先重建成好看的图。**

1. **操作点：** \(\alpha=0.6\) 是事件触发与 RGB 可见性的折中，不是越大越好。
2. **对照：** 运动基线吃亏在模糊与不同步，不是「Kalibr 不够强」。
3. **部署：** 先在 Linux 用官方驱动跑通，再替换相机模块。

## 与其他工作对比

| 对比轴 | 本文 | E2Calib | 闪烁 LED 靶 |
|--------|------|---------|-------------|
| 运动 | 无 | 要 | 无 |
| 专用硬件 | 普通显示器 | 否 | 通常要 |
| 同步 | 粗触发 | 更严 | 常要严格 |

## 工程实践

| 项 | 说明 |
|----|------|
| 默认硬件 | IDS uEye + Prophesee EVK4 |
| 分辨率 | GUI 按 1920×1080 测过 |
| 遮挡 | ChArUco ID 允许部分板可见 |

## 局限与风险

- 极端视角与 0% 亮度会失败。
- OpenEB 在 Windows 需从源码编。
- 精度声明绑该立体基线与显示器像素密度。

### 原文实证边界

表 1 的 0.384 px 是单设置、100% 屏幕亮度的重投影误差；表 2 二十次重复，RGB 模态 0.142 px、事件 0.449 px；两块表的统计量不是同一实验。

## 关联页面

- [AMI-EV](./paper-microsaccade-inspired-event-camera.md) — 事件相机静止纹理
- [SSLA-Det](./paper-sa-2603-06228-low-latency-event-based-object-detection-with.md) — 标定后的异构栈可接异步事件检测
- [Co-Calib](./paper-co-calib-multi-fisheye-calibration.md) — 另一条多相机标定
- [感知栈选型](../queries/robot-perception-stack-selection-loop.md)
- [开源 7 篇系统结构地图](../overview/open-source-7-papers-system-structure-technology-map.md)
- [Robot Sensor Interface and Integration · 机器人传感器接口与集成](../methods/robot-sensor-integration.md)：本文用显示器调制混合 ChArUco 实现无运动、粗同步的异构事件–RGB 立体外参标定与传感器对齐。
- [Robot Visual Perception · 机器人视觉感知流程](../methods/robot-visual-perception.md)：低重投影误差的事件–RGB 立体标定为动态视觉感知与后续手眼标定提供精确几何基础。

## 参考来源

- [固定版本论文原文及核对](../../sources/papers/ranked-health-20261212-180.md)

- [论文摘录](../../sources/papers/simple_evrgb_cal_arxiv_2608_22965.md)
- [仓库归档](../../sources/repos/simple-evrgb-cal.md)
- [具身智能小站 7 篇盘点](../../sources/blogs/wechat_embodied_station_7_papers_vla_intent_space_2026-08-26.md)

## 推荐继续阅读

- [arXiv:2608.22965](https://arxiv.org/abs/2608.22965)
- [GitHub nhessenthaler/simple-evrgb-cal](https://github.com/nhessenthaler/simple-evrgb-cal)
