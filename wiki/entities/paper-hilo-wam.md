---
type: entity
project_id: hilo-wam
tags:
  - paper
  - world-model
  - control
status: complete
updated: 2026-11-05
arxiv: "2611.05023"
code: https://github.com/xywang227/HiLo-WAM
related:
  - ../concepts/world-action-models.md
  - ../methods/generative-world-models.md
  - ../methods/vla.md
  - ../overview/embodied-station-2026-11-05-43-papers-technology-map.md
original: ../../sources/papers/hilo_wam_arxiv_2611_05023.md
sources:
  - ../../sources/papers/hilo_wam_arxiv_2611_05023.md
  - ../../sources/repos/hilo_wam.md
  - ../../sources/blogs/wechat_embodied_station_43_papers_grasp_mesa_airoa_2026-11-05.md
summary: "HiLo-WAM（arXiv:2611.05023）：HiLo-WAM 用稀疏画面跟踪任务进度，用密集画面观察眼前的手物接触，两路信息共同引导动作。"
---

# HiLo-WAM（arXiv:2611.05023）

**HiLo-WAM**（*HiLo-WAM: Decoupling Long-Horizon Task Evolution and Local Dynamics in World Action Models*，[arXiv:2611.05023](https://arxiv.org/abs/2611.05023)，[代码](https://github.com/xywang227/HiLo-WAM)）来自 [具身智能小站 2026-11-05 盘点](../../sources/blogs/wechat_embodied_station_43_papers_grasp_mesa_airoa_2026-11-05.md)，属「世界模型与控制」组。

## 一句话定义

**HiLo-WAM 用稀疏画面跟踪任务进度，用密集画面观察眼前的手物接触，两路信息共同引导动作。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| HiLo-WAM | HiLo-WAM: Decoupling Long-Horizon Task Evolution and Local Dynamics in World Action Models | 本文方法 / 基准的简称 |
| WAM | World Action Model | 世界–动作联合模型 |

## 为什么重要

- 用疏密两种画面预测长程双臂操作。作者在仿真里分别改变时间跨度和采样密度，也在真机上验证。
- 开源结论：**已开源**（步骤 2.5，2026-11-05）。固定快照含 RoboTwin 评测适配与训练入口。
- 同期同组工作见 [接触丰富的手物重定向、分项泛化评测与手持夹爪示范：具身智能小站 11-05 期 43 篇阅读坐标](../overview/embodied-station-2026-11-05-43-papers-technology-map.md)。

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2611.05023](https://arxiv.org/abs/2611.05023) |
| **开源** | **已开源** |
| **要点** | HiLo-WAM 用稀疏画面跟踪任务进度，用密集画面观察眼前的手物接触，两路信息共同引导动作。 |
| **文内指标** | 原文表 3 的同栈延迟对照为 1114.46→380.02 ms；真机评测见 §4.6，不与模拟推理对照合并。 |

## 源码运行时序图

固定公开提交 [`7025bcc5`](https://github.com/xywang227/HiLo-WAM/blob/7025bcc56b8df90a2be21ff58e33709e1600bbae/experiments/robotwin/hilo_wam_policy/deploy_policy.py)。仿真单任务入口 eval_robotwin_single.py 在配置检查后启动 RoboTwin 的 script/eval_policy.py；时序图对齐其中的 HiLo-WAM policy 适配器，不是 GR-3 真机脚本。

```mermaid
sequenceDiagram
  participant E as RoboTwin eval_policy
  participant P as HiLo-WAM policy adapter
  participant M as 世界动作模型
  participant S as RoboTwin 模拟器
  E->>P: eval 转到 step
  opt 动作队列空
    P->>P: 读取图像与本体状态，准备已有关键帧
    P->>M: infer_action，参数包含高低频步数
    M-->>P: 动作块
    P->>P: 保留 replan_steps 范围的动作
  end
  P->>S: take_action，以 qpos 为类型
  P->>P: 按层级设置采集并裁剪实际观察关键帧
```

## 实验与评测

表 3 的逐步优化为：基线 1114.46 ms、部分去噪 723.65 ms、再联合去噪 619.85 ms、再动态跳步 380.02 ms。§4.6 的 Fourier GR-3 真机另测三项任务，每项 10 次，区分固定时限成功和 0–10 阶段进度。

- 原文表 3 的同栈延迟对照为 1114.46→380.02 ms；真机评测见 §4.6，不与模拟推理对照合并。
- **读法：** 本页为索引级摘要，依据公众号转述的官方摘要与仓库信息整理；逐项数字与 baseline 以原文 PDF 为准。

## 与其他工作对比

- 横向索引见 [接触丰富的手物重定向、分项泛化评测与手持夹爪示范：具身智能小站 11-05 期 43 篇阅读坐标](../overview/embodied-station-2026-11-05-43-papers-technology-map.md)；同 arXiv 不重复造页。

## 结论

**用疏密两种画面预测长程双臂操作：作者在仿真里分别改变时间跨度和采样密度，也在真机上验证。**

1. 开源边界：**已开源** — 固定快照含 RoboTwin 评测适配与训练入口。
2. 核心机制：HiLo-WAM 用稀疏画面跟踪任务进度，用密集画面观察眼前的手物接触，两路信息共同引导动作。
3. 复现与选型前核对任务协议、硬件与基准口径，勿直接横比公众号摘录数字。

## 工程实践

高层以稀疏未来表示任务演化，低层密集段关注接触附近的变化；做时间跨度消融时固定动作段和采样密度，再单独改变跨度。时延复测分别记部分去噪、联合去噪、动态跳步，而非把三者视作一项优化。

## 局限与风险

未来画面仍受底座视频模型的语义能力约束，研究未给出复杂任务显式分解的通用保障。真机 OOD 主要是灯光、桌面背景和杂物变化，不能直接推断跨机器人迁移。

## 关联页面

- [world-action-models](../concepts/world-action-models.md)
- [generative-world-models](../methods/generative-world-models.md)
- [vla](../methods/vla.md)
- [embodied-station-2026-11-05-43-papers-technology-map](../overview/embodied-station-2026-11-05-43-papers-technology-map.md)

## 参考来源

- [hilo_wam_arxiv_2611_05023.md](../../sources/papers/hilo_wam_arxiv_2611_05023.md)
- [wechat_embodied_station_43_papers_grasp_mesa_airoa_2026-11-05.md](../../sources/blogs/wechat_embodied_station_43_papers_grasp_mesa_airoa_2026-11-05.md)
- [arXiv:2611.05023](https://arxiv.org/abs/2611.05023)

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2611.05023)
- [https://github.com/xywang227/HiLo-WAM](https://github.com/xywang227/HiLo-WAM)
