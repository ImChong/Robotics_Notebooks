---
type: entity
project_id: lightnav-0-5-flash
project: https://x.com/LightOrigins_/status/2135211906105557236
status: complete
updated: 2026-12-25
tags: [navigation, vla, vln, edge-inference, knowledge-distillation, light-origins]
summary: "LightNav-0.5 Flash：4B 导航模型蒸馏为 0.8B；作者视频报告 Orin Nano 稳态客户端 4.99 Hz，八项可见评测均值 65.60%。"
original:
  - ../../sources/videos/lightnav-0-5-flash-release.md
sources:
  - ../../sources/videos/lightnav-0-5-flash-release.md
  - ../../sources/papers/confluxnav_arxiv_2612_34907.md
related:
  - ./lightnav-0-5.md
  - ./paper-confluxnav.md
  - ./light-origins.md
  - ../tasks/vision-language-navigation.md
  - ../tasks/zero-shot-object-navigation.md
  - ../methods/robot-navigation-workflow.md
---

# LightNav-0.5 Flash：端侧通用导航蒸馏模型

## 一句话定义

以 4B [LightNav-0.5](./lightnav-0-5.md) 为教师蒸馏出 0.8B 导航模型，目标是在机器人本地有限算力下持续执行视觉与语言条件导航；这是独立的端侧模型版本，不是原 4B 代码仓库的新名字。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| VLN | Vision-and-Language Navigation | 按图像与自然语言导航 |
| SR | Success Rate | 任务成功率 |
| OVON | Open-Vocabulary Object Navigation | 开放词汇目标物体导航 |
| KD | Knowledge Distillation | 从较大教师模型迁移知识 |
| Hz | Hertz | 每秒事件次数，须注明测量对象 |

## 核心信息

| 项目 | 内容 |
|---|---|
| 机构 | 亮源新创（Light Origins） |
| 首次预告 | 2026-12-03 [LightNav-0.5 技术发布](https://www.lightorigins.com/en/blog/lightnav-0.5) |
| 端侧发布 | 2026-12-22 [官方原帖及视频](https://x.com/LightOrigins_/status/2135211906105557236) |
| 模型 | 4B → 0.8B 蒸馏；参数量减少 80% |
| 展示 | 单块 Jetson Orin Nano 的轮式平台，按文字指令沿道路前进 |
| 产物 | 截至 12-22，未查到 Flash 独立公开 checkpoint、源码和训练配方；4B 已有公开代码及权重 |

## 为什么重要

高层导航模型的决策周期和运动底盘的控制周期是两个不同的实时约束。把 4B 模型缩到 0.8B 可以减少端侧部署压力，但评测显示开放词汇未见目标的能力降幅更大。因此要同时检查吞吐、延迟尾部、导航成功率和停止/接管，而不是只比参数量。

## 核心原理与流程

官方原帖明确模型由 4B 蒸馏而来；展示视频说明视觉、文字指令与运动输出形成闭环，但未公布学生骨干、蒸馏损失、量化精度、实际张量索引、轨迹 token 和控制适配的细节。以下是发布材料支持的模块级流程，不是源码时序图。

```mermaid
flowchart LR
    T["LightNav-0.5 教师 4B"] --> D["知识蒸馏：具体训练细节未披露"]
    D --> F["LightNav-0.5 Flash 0.8B"]
    C["相机观测"] --> F
    I["文字导航指令"] --> F
    F --> O["导航命令／轨迹展示"]
    O --> R["轮式机器人执行"]
    R --> C
```

## 评测：性能保留不是绝对成功率

官方 50.43 秒视频约 34–35 秒处的雷达图公开了八项设置的 SR（%）：

| 设置 | 4B | Flash 0.8B |
|---|---:|---:|
| R2R-CE | 79.5 | 74.1 |
| RxR-CE | 85.3 | 76.9 |
| HM3D v1 | 80.1 | 80.0 |
| OVON Seen | 63.0 | 59.5 |
| OVON Synonyms | 65.3 | 60.4 |
| OVON Unseen | 58.0 | 44.5 |
| StopWatch | 58.5 | 53.8 |
| EVT-Bench DT | 82.8 | 75.6 |
| 八项等权均值（据图复算） | 71.5625 | 65.60 |

两均值之比 91.668%，与发布的 **91.7% 保留率** 一致。OVON Unseen 下降 13.5 个百分点，不能用整体保留率掩盖。转述材料的“九项 65.24%”未取得相应的第九项官方表，不能用上述八项直接确认；视频也未明确全部评测的相机视野、样本数及测试协议。

同系列后训练技术报告 [ConfluxNav](./paper-confluxnav.md) 另列 0.8B 实验，采用与 Flash 发布视频不同的评测集合。两者的权重对应关系仍待官方确认。

## 工程实践：端侧速度与接口

官方约 38–39 秒处折线图明确标题为稳态客户端频率（Steady-state client rate），非电机控制、相机采样率或单次网络前向的独立延迟。

| Jetson 平台 | Flash 稳态客户端 Hz | 频率倒数（约 ms） |
|---|---:|---:|
| Orin Nano | 4.99 | 200.4 |
| Orin NX | 5.90 | 169.5 |
| AGX Orin | 11.29 | 88.6 |
| Thor | 20.49 | 48.8 |

频率倒数只是平均输出周期的换算，不证明采集到执行延迟或 P99。4B 折线在 Nano/NX 标叉，不能写成实测 0 Hz；画面没有给出两平台失败原因。转述中“针孔相机输入”未经该图表单独确认。发布视频含一段沿公园路面转向并继续前进的真机定性展示，不能当成真机多场景成功率。

验收建议（非作者实验）：固定相机模型、图像分辨率、功耗档、量化和后端；记录冷启动、稳态更新率、P50/P95/P99、丢帧、内存与停止响应；再以相同路线比较教师和学生的成功率、碰撞、任务完成时间。部署前另确认导航输出单位、坐标系、动作序列和底盘控制仲裁。

## 源码运行时序图

不适用：截至 2026-12-22 未见 Flash 专用公开权重或可运行实现。原 4B 版 [代码](https://github.com/lightorigins/LightNav-0.5) 和 [模型](https://huggingface.co/LightOriginsHQ/LightNav-0.5) 可参考其 [已核验服务接口](./lightnav-0-5.md)，不能直接认定 Flash 沿用同一输入输出或许可。

## 局限与风险

- 公开一手材料为完整发布帖与配套演示，不是独立技术报告；蒸馏目标、学生模型结构、训练数据和完整九项测试条件未公布。
- 官方模型列表、网站及 GitHub 未列可直接下载 Flash 的入口，不能把发布或试用邀请写成已经开源。未独立运行 Jetson 或真机。
- 公开道路导航必须有独立安全策略及接管；高层客户端频率不代表底盘避障/急停频率。

## 关联页面

- [LightNav-0.5](./lightnav-0-5.md) · [亮源新创](./light-origins.md)
- [ConfluxNav](./paper-confluxnav.md) — 同系列后训练报告中的 0.8B 实验。
- [视觉语言导航](../tasks/vision-language-navigation.md) · [零样本目标导航](../tasks/zero-shot-object-navigation.md) · [导航工程流程](../methods/robot-navigation-workflow.md)
- [导航纵深路线](../../roadmap/depth-navigation.md)

## 参考来源

- [官方 Flash 发布帖与完整演示视频核验](../../sources/videos/lightnav-0-5-flash-release.md)
- [ConfluxNav 论文归档](../../sources/papers/confluxnav_arxiv_2612_34907.md) — 论文评测与 Flash 发布视频的对应边界。
- [4B 底座技术发布](../../sources/blogs/lightorigins_lightnav_0_5_2026-12-03.md)

## 推荐继续阅读

- [LightNav-0.5 Flash 官方发布](https://x.com/LightOrigins_/status/2135211906105557236)
- [4B 底座技术报告](https://www.lightorigins.com/en/blog/lightnav-0.5)
