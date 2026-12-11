---
type: entity
tags: [paper, curated-index, awesome-egocentric-vision, sun254667-ego]
status: complete
updated: 2026-12-12
venue: "AAAI 2026"
project_id: gaze2nav
code: https://github.com/Polluxiaga/Gaze2Nav
summary: "Gaze2Nav 从第一视角预测人类注视，匹配并保留显著行人的实例掩码，再结合 RGB 预测人类未来路点。论文结果来自人类轨迹离线评测，并非真机避碰验证。"
related:
  - ../entities/awesome-egocentric-vision.md
  - ../overview/sun-awesome-ego-technology-map.md
  - ../methods/behavior-cloning.md
  - ../methods/robot-navigation-workflow.md
  - ../methods/smooth-navigation-path-generation.md
original:
  - ../../sources/papers/sun_awesome_ego_noarxiv_063_learning-from-human-gaze-human-like-robo.md
sources:
  - ../../sources/papers/sun_awesome_ego_noarxiv_063_learning-from-human-gaze-human-like-robo.md
  - ../../sources/papers/sun_awesome_ego_catalog.md
  - ../../sources/repos/awesome-egocentric-vision.md
---

# Gaze2Nav / 从人类注视学习密集人群导航

**Learning from Human Gaze: Human-like Robot Social Navigation in Dense Crowds**，Zhecheng Yu、Yan Lyu 等，AAAI 2026，18728–18736 页。对应 Awesome Egocentric Vision 编号 063/249。

## 一句话定义

先预测人会看向哪里，再识别值得关注的行人，把语义掩码和画面一起交给路点预测器。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| BC | Behavior Cloning | 从示范拟合未来运动 |
| UWB | Ultra-Wideband | 采集受试者二维位置 |
| ADE | Average Displacement Error | 预测各步与人类轨迹位置的平均距离 |
| FDE | Final Displacement Error | 末端一步的位置误差 |
| KL | Kullback–Leibler Divergence | 约束注视与动作网络的注意力分布 |

## 为什么重要

人群中的注意力会随情境而变：跟随、超越和横穿并非同一类视觉决策。把注视点和可追踪的行人实例分开，可在短暂转移注视后仍保留尚可见的重要对象，而不是只输入一个热图。

## 核心机制

- GazeNav 将 4 名参与者在校园及 4 条街道的第一视角画面、眼动与 UWB 人类轨迹同步到 5 Hz。表 1 总计 103.54 分钟、约 8.35 km；93.5% 的注视落在行人上（注视计数口径）。
- 用近帧 RGB 与过去的注视图预测当前注视位置，将落入跟踪实例掩码的行人标为显著。若过去短窗内显著且仍可见，也保留在二值显著图中。
- 规划器以 RGB 和语义显著图预测后续路点。论文分别训练两个模块，用注意力 KL 正则在注视预测和动作规划之间传递信号，评测按轨迹作 80/20 切分。

```mermaid
flowchart LR
    A["近帧 RGB 和过去注视图"] --> B["Gaze Predictor"]
    B --> C["当前注视位置"]
    D["行人实例跟踪掩码"] --> E["命中掩码和短窗保留"]
    C --> E
    E --> F["语义显著图"]
    F --> G["结合 RGB 预测未来路点"]
```

## 评测与对比

- 表 2：Gaze2Nav 相对 ViNT+CGL，ADE **0.3005 → 0.2541**（-15.4%），FDE **0.6994 → 0.6536**，Fréchet 距离 **0.7774 → 0.7124**。这是对记录中人类轨迹的离线预测误差。
- 表 4：显著行人掩码 **F1 0.8755**，直接预测掩码的对照 **0.5739**，不能把这个 F1 写成真机避碰率。表 3 分别报告跟随、超越、横穿的 ADE。
- 图 7 展示预测和注意图；它不能替代部署的碰撞、让行及停机统计。论文结尾把物理机器人部署列为后续工作。

## 工程实践

作者仓库版本 [d4e4878](https://github.com/Polluxiaga/Gaze2Nav/tree/d4e4878f16f54fc52321042de3be7b4292e20234) 已核对。仓库要求准备逐帧 JPG、实例掩码 CSV、注视与轨迹等 PKL；未见随仓数据或权重及根目录许可证。定位输入必须有同步与坐标定义；别把真实人类轨迹采集误读为机器人测试。

### 源码运行时序图

```mermaid
sequenceDiagram
    participant T as run_deep_sort.py
    participant S as create_data_splits.py
    participant P as train.py
    participant D as ObsDataset 或 ActDataset
    participant L as train_eval_loop
    T->>T: 检测和追踪行人以导出逐帧掩码
    S->>S: 生成按轨迹划分的名称列表
    P->>D: 读取划分列表、画面与对应轨迹产物
    alt ifgenerate
        P->>P: 载入对应模型并生成注视等中间产物
    else 训练或评测
        P->>L: 根据 method 传入观测模型或行动模型
    end
```

## 局限与风险

参与者仅 4 名，切分单位是轨迹而非人群或城市；预测误差小不保证闭环通过，掩码跟踪失误也会传递。源码只静态核查，未训练、未部署。

## 结论

该方法可用于研究怎样把隐含注视线索变成可检查的运动条件，但安全验收仍须独立做真实机器人闭环。

## 关联页面

- [行为克隆](../methods/behavior-cloning.md) · [机器人导航工作流](../methods/robot-navigation-workflow.md) · [平滑导航轨迹](../methods/smooth-navigation-path-generation.md)
- [Awesome Egocentric Vision 技术地图](../overview/sun-awesome-ego-technology-map.md)

## 参考来源

- [原文及固定源码核对](../../sources/papers/sun_awesome_ego_noarxiv_063_learning-from-human-gaze-human-like-robo.md)
- [AAAI 会议页](https://ojs.aaai.org/index.php/AAAI/article/view/38941)

## 推荐继续阅读

- 对照原文图 5–7 与表 2–4，区分向谁看、怎么预测路径，以及是否实际执行。
