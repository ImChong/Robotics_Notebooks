---
type: entity
project_id: changejepa
arxiv: "2612.32781"
project: https://changejepa.github.io/
code: https://github.com/1e12Leon/ChangeJEPA
weights: https://huggingface.co/1e12Leon/ChangeJEPA
tags: [paper, jepa, world-models, visual-planning, mpc, hohai, sjtu, ecnu, cowarobot]
status: complete
updated: 2026-12-31
summary: "冻结 LeWM 编码并递推预测任务几何的变化，用 CEM 匹配目标变化、视觉反馈重测；四个受控仿真平均97.81%，10%数据95.69%，人工几何代理和遮挡限制泛化。"
original: ../../sources/papers/changejepa_arxiv_2612_32781.md
sources:
  - ../../sources/papers/changejepa_arxiv_2612_32781.md
  - ../../sources/sites/changejepa.md
  - ../../sources/repos/changejepa.md
related:
  - ./paper-fast-leworldmodel.md
  - ../methods/model-predictive-control.md
  - ../methods/generative-world-models.md
---

# ChangeJEPA：仅预测几何变化的视觉目标规划

## 一句话定义

让动作条件世界模型观察完整场景但只预测任务相关的可测几何变化，再通过 CEM 选择与所需变化最匹配的动作，执行后用新观测重新测量剩余目标。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| JEPA | Joint Embedding Predictive Architecture | 联合嵌入预测 |
| CEM | Cross-Entropy Method | 通过精英样本更新搜索分布 |
| MPC | Model Predictive Control | 滚动优化执行与反馈 |
| RGB | Red Green Blue | 这里的观测和目标均为彩色图像 |

## 核心信息

| 项 | 内容 |
|---|---|
| 作者 | Liang Yao、Fan Liu、Hongbo Lu、Xiang Gu、Yijun Shen、Chuanyi Zhang、Pai Peng |
| 机构 | 河海大学、水利部水大数据技术重点实验室、上海交通大学、华东师范大学、酷哇科技（COWARobot） |
| 论文 | v2，2026-12-29；v1 2026-12-20 |
| 实际资源 | 2026-12-29 代码发布；2026-12-30 全部24预测器、编码器、检索/示例数据发布 |

## 为什么重要

房间的墙不必被预测成未来像素，但是必须被观察才能预测动作是否被阻挡。分离「预测时需要的信息」和「规划评分所需的信息」，当成本只取决于少量几何量时，可让模型用更窄的输出进行规划。

## 核心机制与流程总览

固定观测历史和共同起点 $q_0$，任务几何变化 $Δ=q-q_0$（角度采用最短弧）。如果任务成本只依赖几何且变化表示可在锚点恢复几何，精确变化与绝对几何保留成本、排序与最优动作；锚点无关度量不必重构绝对状态。代理误差、变化预测误差和目标测量误差合为 $η$，有限候选覆盖差 $γ$，单次采样最优 regret ≤2η+γ；精英均值可能额外偏离采样最优，不能当闭环稳定性/成功率保证。对部分可观测随机动力学，均值尤其不能替代非线性成本所需联合分布。

| 任务 | 动作维度 | 每时域预测量 | 评分 |
|---|---:|---|---|
| TwoRoom | 2 | 红色 agent 图像位移 2 | 2 |
| PushT | 2 | 推杆/块位移、T朝向 5 | 5 |
| Reacher | 2 | 肩/肘角 2 | 2 |
| Cube | 5 | 方块、夹爪二维位移与 log 尺度各3 | 只方块3 |

用共同 LeWM 数据，每任务冻结10轮预训的 ViT-Tiny 视觉编码、投影、动作编码器，递推轻量 MLP 与32维记忆；每5动作块预测增量并累积，5/10/15/20/25步可见坐标上训练，编码器仍读取全场景。L20、AdamW、40轮、batch512，约96K可更新参数，不含encoder预训。

```mermaid
flowchart LR
 A["当前与历史 RGB / 候选动作块"] --> B["冻结 LeWM 编码与 RGB 几何测量"]
 B --> C["递推累计几何变化"]
 D["目标图像和当前图像"] --> E["重测期望变化和可见掩码"]
 C --> F["CEM 评分与搜索"]
 E --> F
 G["训练库相似动作检索"] --> F
 F --> H["执行25动作或后续5动作"]
 H --> I["新 RGB + 当前状态"]
 I --> A
 I --> E
```

第一次以相似训练轨迹初始化，CEM 300候选取30精英、25步动作；纠正阶段60/6、最多15步预测只执行5步（共50步预算）。PushT 30轮、其余10轮。纠正误差来自最新/目标图的实际重测，使用三连续时刻窗口最大误差的最小值（块间插值可能漏掉中间运动）；没有可见目标坐标时成本全 tie，不能判成功。

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant I as infer.py / evaluate.py
  participant M as model.load
  participant P as Planner
  participant R as rgb.measure / Library
  participant C as GoalCost
  participant N as Motion
  participant E as Simulator / observations
  I->>M: 加载 encoder、predictor、scaler
  I->>P: plan 当前图和目标图
  P->>R: 几何测量，首次检索训练动作
  loop CEM 候选迭代
    P->>C: 标准化候选块
    C->>N: action encoder + Motion
    N-->>C: 累积变化
    C-->>P: 终点或窗口代价
  end
  P-->>I: native units 初次25动作
  I->>E: evaluate执行及读取RGB历史
  E-->>P: 重新测量目标误差后续5动作
```

依据固定源码 `infer.py`、`model.py`、`planning.py::Planner/GoalCost/Library`、`evaluation.py::FeedbackPolicy`。离线示例预测 PushT 25动作输出5×5，初次规划25×2；真实模拟器评估另走 `evaluate.py`。

## 实验评测与对比

| 作者报告 | TwoRoom | PushT | Reacher | Cube | 平均 |
|---|---:|---:|---:|---:|---:|
| ChangeJEPA | 99.78% | 96.89% | 100% | 94.56% | 97.81±0.29% |

每任务150留出对，50步，3数据划分×2初始化；10%数据95.69%，编码器、拟合、检索库都同比限制。LeWM 作者复现83.72%、仅匹配变化并减预测目标90.72%、同一联合 predictor 重测目标97.97%、去掉辅助特征预测97.81%。同一模型只改评分规则的 PushT 反事实配对 61.97%→90.24%。L20 首次规划232.5±32.2 ms，LeWM 919.4±128.6 ms，3.95×；包括图处理/CEM，不含后续纠正或端到端周期。重着色50.69%、四干扰物51.97%说明几何代理依赖观测。

## 工程实践与局限

固定代码版本 `dbc1b3bb`，HF `33466c34` 实见83文件、24预测器、12编码器、每任务示例和检索库共约395.4 MiB（作者模型卡），模型 Apache-2.0，GitHub 根无 LICENSE，LeWM 子目录 MIT 不自动覆盖自研代码。支持 CPU 离线 `infer.py predict/plan`、`verify.py --plan`、另行模拟器闭环 `evaluate.py`。19核心 Python AST 通过，源隔离4/4断言通过；当前环境没有 torch/cv2/h5py，未跑完整CPU单测、下载权重、执行真机/训练。已知色块、轮廓和任务几何是人工给定，Cube 表观尺寸不是无歧义公制深度；跨本体、真实光照、遮挡或目标不可见时需验证代理与真目标的关系。

## 结论

ChangeJEPA 是任务几何足够可观测时的低维预测/规划示范，不是能自由发现任何任务表征的通用控制器。
- 区分观测维度和需要预测的坐标维度。
- 比较固定模型/预算的评分规则与反馈，不把全部收益归于网络架构。
- 先按可见性和标定验目标代理，记录无坐标、排序并列及失败样本。
- 首次规划时延不能当成闭环控制频率；真机安全和动力学泛化需另验。

## 关联页面

- [Fast LeWorldModel](paper-fast-leworldmodel.md)：动作前缀并行 latent 预测的效率对照。
- [MPC](../methods/model-predictive-control.md)：有限时域搜索与重测反馈。
- [生成式世界模型](../methods/generative-world-models.md)：对照像素/latent/几何预测目标，ChangeJEPA 不生成未来视频。
- [WAM 纵深 Stage 1](../../roadmap/depth-wam.md)

## 参考来源

- [论文 v2 通读](../../sources/papers/changejepa_arxiv_2612_32781.md)
- [官方项目](../../sources/sites/changejepa.md)
- [固定实现与模型](../../sources/repos/changejepa.md)

## 推荐继续阅读

- [论文 v2 及附录 A–G](https://arxiv.org/html/2612.32781v2)
- [模型卡](https://huggingface.co/1e12Leon/ChangeJEPA)
