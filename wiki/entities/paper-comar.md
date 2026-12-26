---
type: entity
project_id: comar-contact-map-representation
arxiv: "2612.22294"
project: https://braincotech.github.io/brainco-revohuman-sdk/techreport/#report
tags: [paper, brainco, tactile-sensing, manipulation, cross-embodiment]
status: complete
updated: 2026-12-25
summary: "以头相机坐标的时序接触点、法向、传感响应表达灵巧操作；RevoHuman 静态指尖定位 5.26 mm，跨具身转移仍未验证。"
original:
  - ../../sources/papers/comar-arxiv-2612-22294.md
  - ../../sources/sites/brainco-comar-techreport.md
sources:
  - ../../sources/papers/comar-arxiv-2612-22294.md
  - ../../sources/sites/brainco-comar-techreport.md
  - ../../sources/repos/brainco-revohuman-sdk.md
related:
  - ./brainco-revohuman.md
  - ../methods/robot-sensor-integration.md
  - ../methods/robotic-manipulation-systems.md
  - ../concepts/tactile-sensing.md
---

# CoMaR：跨具身灵巧操作的接触图表征

[论文 arXiv:2612.22294v2](https://arxiv.org/abs/2612.22294v2) · [完整版技术报告](https://braincotech.github.io/brainco-revohuman-sdk/techreport/#report) · [公开人类数据](https://huggingface.co/datasets/BrainCoTech/BrainCo-CoMaR-RevoHuman) · [采集 SDK](https://github.com/BrainCoTech/brainco-revohuman-sdk)

## 一句话定义

不直接复制异构手的关节角，而把每个触觉点的空间位置、外法向、法向传感响应与时刻记录为接触图，使人手数据具备可映射到机器人相机坐标的几何接口。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| CoMaR | Contact Map Representation | 接触图表征 |
| FK | Forward Kinematics | 正运动学定位各触觉点 |
| UTIT | U Touch I Touch | 末节表面接触定位测试 |
| SNR | Signal-to-Noise Ratio | 接触与非接触信噪比 |
| MCAP | MCAP | 多模态时间戳容器格式 |

## 核心信息

| 字段 | 内容 |
|---|---|
| 机构 | 强脑科技（BrainCo） |
| 论文 | 2026-12-22 arXiv v2，6 页；官网扩展技术报告含 A.1–A.5 |
| 任务 | 人类灵巧操作数据采集与测量链评估 |
| 硬件 | RevoHuman，21 角度与 241 个触觉点/手，掌部无感测 |
| 开放 | 人类数据公开，采集 SDK 部分源码和二进制发布；未见完整 CoMaR 策略训练/跨具身控制实现 |

## 为什么重要

同一种接触意图可以通过不同关节姿态完成；仅监督指尖几何会丢失指中段、近端及侧面接触。CoMaR 的贡献是记录可用于这一问题的时空接触观测，而不是已证明任何机器人手都能以它执行人类任务。

## 核心原理与流程总览

对每个 sensing site (k)，记录 (c_k(t)=(t,p_k(t),n_k(t),f_k(t)))。位置为三维，法向为单位向量并指向手外的物体，(f_k) 是名义法向传感响应（非完整力矢量）。整手 map 包含所有 N 个点；无接触令响应为零，报告采用静止基线参考后 0.05 N 名义尺度作为阈值。2 手共 482 点；点在非接触状态仍有几何位置，不能称其为物体接触点。

先在每个 finger segment 的局部坐标定义 nominal taxel，结合 21 个编码器和腕部 tracker，通过 FK 得到世界坐标。点的齐次变换为 `W_T_H · H_T_B · B_T_L(q) · L_p`，法向只使用旋转部分。再以当时的头相机位姿将位置及法向变换到头相机系，时间轴通过采样时刻对齐。20 N 量程和 0.01 N 分辨率是额定规格，不是实际力的可溯源精度。

```mermaid
flowchart LR
    Q["21 关节编码器与局部 taxel 布局"] --> FK["手模型正运动学"]
    TR["腕部与头部追踪器"] --> FK
    FK --> Geo["三维位置和外法向"]
    T["法向触觉响应"] --> Sync["各流采样时刻匹配与基线参考"]
    Geo --> Sync
    Cam["头相机坐标"] --> Sync
    Sync --> Map["时间序列 CoMaR 接触图"]
    Map --> Dataset["同步多模态演示数据"]
    Dataset -.-> Transfer["待验证：可行接触求解与跨手策略"]
```

## 接触测量实验与采集方式对比

| 证据 | 作者结果 | 口径 |
|---|---|---|
| UTIT 接触定位 | 5.26 vs 19.82 mm | 左手 5 指 ×10 静态位置 hold；目标到末节表面距离，非逐 taxel 定位 |
| UTIT 中位 / 范围 | 4.50 / 1.8–14.2 mm vs 17.45 / 4.5–48.4 mm | 戴设备 vs headset bare-hand 跟踪 |
| 75 任务采集成功率 | 戴手套 98.5%；裸手视频 99.6%；遥操作 47.1% | 各任务每条件 10 次；失败及未记录均计入，后者是双臂五指机器人 |
| 每千成功段归一耗时 | 4.6 h / 3.9 h / 20.5 h | 对比遥操作约 4.4×，并非实际每条件录了 1000 次 |
| 单次尝试耗时中位数 | 15.3 / 13.7 / 30.2 s | 同上顺序 |
| 相机重投影 | median 4.2 px / P90 7.3 px | 1920 px 宽图像，单独未用于配准的静态帧之较差手；非独立全手真值 |

§8 和论文 §VI 报告 104 任务、约 100 h、约 18,000 段，八类动作；中近节贡献 22–35% 响应，工具使用接触时间 58%，抓放 33%。内侧相向表面的接触频次为外侧的 2–5 倍。此为论文及报告快照，不将其等同于公开 HF 当前文件数量。

## 结论

**CoMaR 现阶段是接触数据的测量与统一表示，不是已复现的跨具身策略。**

- 采集任务成功率与最终机器人自主操作成功率必须分开。
- 5.26 mm 静态左手结果不能推及动态全指、全手或受力精度。
- 先验证坐标、时间、有效点掩码与基线，再训练接触感知模型。
- 正常响应可约束摩擦能力，但没有剪切力、物体位姿、摩擦系数时不能恢复完整接触 wrench；不同具身仍有可达性、力限与稳定性约束。
- Real-to-Sim 是腕姿和关节角驱动的定性回放，没有将实测触觉作为输入。跨手 transfer 尚未实验。

## 源码运行时序图

**不适用（论文的接触图生成全链和跨具身策略并未发布可运行入口）**。采集侧真实 SDK 运行时序见 [RevoHuman 产品与 SDK](brainco-revohuman.md)，不能把采集脚本当作策略训练或触觉力逆解。

## 工程实践

先用静态已知目标验证空间定位、静止无接触窗口基线、采样时间一致性，再针对动态操作做独立验证。采集 SDK 与完整标注及跨手策略的开放范围不同，应在复现实验中保留原始流、名义标定和有效位。

## 局限与风险

没有逐 taxel 空间及力标定，TPU 环和软组织会位移，名义尺度不代表真实牛顿力。无掌部触觉、无切向响应、无物体位姿。头 tracker 去除恒定偏移后 P95 9.16 ms、最大 11.51 ms；运动相关延迟未补偿。未验证跨具身真实执行。

## 关联页面

- [RevoHuman 产品与 SDK](brainco-revohuman.md)：采集设备与接口。
- [机器人传感器集成](../methods/robot-sensor-integration.md)：时间对齐与坐标。
- [操作系统与末端执行器](../methods/robotic-manipulation-systems.md)：接触目标必须满足设备本体约束。
- [触觉感知](../concepts/tactile-sensing.md)
- [接触操作纵深路线](../../roadmap/depth-contact-manipulation.md)

## 参考来源

- [论文全文归档](../../sources/papers/comar-arxiv-2612-22294.md)
- [官网完整技术报告归档](../../sources/sites/brainco-comar-techreport.md)
- [采集 SDK 归档](../../sources/repos/brainco-revohuman-sdk.md)

## 推荐继续阅读

- [原文 PDF](https://arxiv.org/pdf/2612.22294v2)
- [官方报告附录](https://braincotech.github.io/brainco-revohuman-sdk/techreport/#appendix-a)
