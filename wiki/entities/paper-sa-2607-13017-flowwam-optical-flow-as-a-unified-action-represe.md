---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2027-01-02
arxiv: "2607.13017"
venue: "arXiv 2026"
code: https://github.com/YixiangChen515/FlowWAM
summary: "Optical flow as a unified action representation for WAMs."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/sun_awesome_wm_2607_13017_flowwam-optical-flow-as-a-unified-action.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
original: ../../sources/papers/sun_awesome_wm_2607_13017_flowwam-optical-flow-as-a-unified-action.md
authors:
  - "Yixiang Chen"
  - "Peiyan Li"
  - "Yuan Xu"
  - "Qisen Ma"
  - "Jiabing Yang"
  - "Kai Wang"
  - "Jianhua Yang"
  - "Dong An"
  - "He Guan"
  - "Gaoteng Liu"
  - "Jianlou Si"
  - "Jun Huang"
  - "Jing Liu"
  - "Nianfeng Liu"
  - "Yan Huang"
  - "Liang Wang"
---

# FlowWAM

**FlowWAM: Optical Flow as a Unified Action Representation for World Action Models** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 194/571** 篇，分组 **62 Joint WAM & Unified VLA-World Models**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2607.13017v1 作者元数据](https://arxiv.org/abs/2607.13017v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

Optical flow as a unified action representation for WAMs.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Optical flow as a unified action representation for WAMs.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
  VID["视频帧"] --> OF["光流估计"]
  OF --> HSV["HSV 色轮编码<br/>光流转为与 RGB 同格式的 flow 视频"]
  VID --> VAE["冻结 VAE 编码器"]
  HSV --> VAE
  REF["参考图像 I0 + 语言指令"] --> DIT
  VAE --> DIT["双流 DiT<br/>RGB / Flow 流各有 patch embed 与输出头<br/>共享 Transformer 块，联合自注意力"]
  DIT -->|"策略模式：RGB 与 Flow 均从噪声去噪"| GEN["生成未来 RGB 与 Flow"]
  GEN --> AEX["Action Expert<br/>交叉注意各层 RGB / Flow 隐状态 + 本体状态<br/>flow matching 预测动作块"]
  AEX --> ACT["可执行机器人动作"]
  DES["期望运动轨迹的 Flow"] -->|"世界模型模式：Flow 固定，仅去噪 RGB"| DIT
  DIT -.-> WM["符合指定运动的未来 RGB 视频"]
  subgraph TRN["两阶段训练"]
    S1["阶段 1：无动作标注的人类视频 EgoDex<br/>仅优化视频损失，更新双流 DiT"] --> S2["阶段 2：RoboTwin 2.0 联合训练<br/>视频损失 + 动作损失，接入 Action Expert"]
  end
```

图依据：论文 §3.1–§3.4 / Fig.2；两阶段训练细节见附录 A.2。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 194/571 |
| 分组 | 62 Joint WAM & Unified VLA-World Models |
| 出处 | arXiv 2026 |
| 论文 | <https://arxiv.org/abs/2607.13017> |
| 代码/项目 | <https://github.com/YixiangChen515/FlowWAM> |

## 核心机制（归纳）

### 策展导读要点

Optical flow as a unified action representation for WAMs.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2607.13017) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **62 Joint WAM & Unified VLA-World Models** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「FlowWAM」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **62 Joint WAM & Unified VLA-World Models**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 局限与风险：常见误区

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 工程实践

- 官方仓在 `Wan2.2-TI2V-5B` 上实现光流统一动作表征：服务端入口 `inference/flow_action_server.py` 通过 WebSocket（`msgpack + numpy`）按观测执行「RGB+Flow 联合去噪 → t=0 中间特征捕获 → `ActionExpertIDM` 动作解码」三阶段推理。

## 源码运行时序图

以下时序基于官方仓库 `YixiangChen515/FlowWAM @ 68abaa2` 中的 `inference/flow_action_server.py` 与 `inference/action_dit.py` 整理：

```mermaid
sequenceDiagram
    autonumber
    participant Client as RoboTwin 评测客户端
    participant Srv as inference/flow_action_server.py
    participant DiT as 双流 Video DiT (RGB + Flow)
    participant Cap as inference/dual_stream_capture.py
    participant IDM as ActionExpertIDM (inference/action_dit.py)

    Client->>Srv: 建立 WebSocket 并接收模型 metadata
    loop 闭环观测-控制
        Client->>Srv: 发送当前 RGB 观测序列 (msgpack + numpy)
        Srv->>DiT: Stage 1 从噪声联合去噪生成未来 RGB 与光流视频
        DiT->>Cap: Stage 2 在 t=0 捕获各层 [rgb, flow] 隐藏状态
        Srv->>IDM: Stage 3 将捕获特征通过交叉注意力注入 ActionExpertIDM 去噪
        IDM-->>Srv: 返回归一化后动作块
        Srv-->>Client: 下发连续多步机械臂执行动作
    end
```

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2607_13017_flowwam-optical-flow-as-a-unified-action.md`](../../sources/papers/sun_awesome_wm_2607_13017_flowwam-optical-flow-as-a-unified-action.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2607.13017>
- [arXiv PDF](https://arxiv.org/pdf/2607.13017)：已通读方法部分（实验与附录以略读为准）：§1 Introduction、§3.1 总览、§3.2 统一视频-光流生成、§3.3 光流隐变量动作预测、§3.4 训练，略读附录 A.2 两阶段训练

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2607.13017)
