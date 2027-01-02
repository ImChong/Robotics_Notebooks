---
type: entity
project_id: paper-dexloop
arxiv: "2612.29272"
project: https://dexmal.github.io/dexloop/
status: complete
updated: 2027-01-02
tags: [paper, robotics, robot-learning-data-pipelines, hil-hybrid-imitation-learning, dexmal]
summary: "边缘保留控制与接管权、云端异步执行采集后训练，16个独立真机任务平均93.1%，三任务在线HIL流程周转缩短3.9–8.3倍；GitHub公开静态项目页、报告及汇总数据，未发布运行栈。"
original: ../../sources/papers/paper-dexloop.md
sources:
  - ../../sources/papers/paper-dexloop.md
  - ../../sources/sites/dexloop.md
  - ../../sources/repos/dexloop-website.md
related:
  - ../methods/robot-learning-data-pipelines.md
  - ../methods/hil-hybrid-imitation-learning.md
authors:
  - "Long Yang"
  - "Xiaohang Shi"
  - "Xianchi Deng"
  - "Chao Wang"
  - "Siyu Zhang"
  - "Biao Wang"
  - "Zhiyu Duan"
  - "Ze Yu"
  - "Botao Liu"
  - "Kangjun Guo"
  - "Jie Zhao"
  - "Kai Liu"
  - "Bin Xie"
  - "Tiancai Wang"
---

# DexLoop：边缘执行与云端异步真机后训练 / DexLoop: A Scalable, Generalizable, Asynchronous Learning System for Real-World Robot Post-Training

> 署名核对（2027-01-02）：[arXiv:2612.29272v1 作者元数据](https://arxiv.org/abs/2612.29272v1)；论文标题与本节点或对应原文归档核对一致。机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

让机器人侧继续实时执行和收集纠错样本，云端独立更新策略并回传版本。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
| --- | --- | --- |
| HIL | Human-in-the-Loop | 人工参与纠错与数据采集 |
| SFT | Supervised Fine-Tuning | 用收集到的动作数据监督微调策略 |
| RL | Reinforcement Learning | 用交互经验和奖励优化策略 |

## 为什么重要

| 核心信息 | 内容 |
|---|---|
| 机构 | 原力灵机（Dexmal） |
| 论文 | arXiv:2612.29272v1，2026-12-17 |
| 官方 GitHub | [网站源码及统计表](https://github.com/dexmal/dexloop)，不是后训练栈源码 |

采数、接管、训练和模型发布的时间尺度不同。让学习进程与容易被延迟和断线影响的通信分开，便于定位一次等待到底花在哪里。

## 方法与核心原理

边缘 Agent Gateway 是硬件唯一授权者，云端只产生动作建议；观测在采集前打版本标签，POLICY/HUMAN/STOP 独占控制权，接管与恢复令过期建议失效。RTC 在边缘消费动作块并按已执行 tick 估计延迟；推理双向通道与独立 FIFO 人工示范通道分离，按序持久化，云端回执后回收本地数据。Gateway 的执行记录分别保存请求 q_raw、夹紧后 q_safe、观测 q_curr；学习数据按 authority 和 episode 边界切窗，而非把所有预测动作当成示范。Cloud Rollout Engine、Replay Engine、Policy Learner 分别运行，权重仅在动作块边界切换，非低层实时循环直接训练。

```mermaid
flowchart TD
    CAM["三视角 RGB 与14DoF观测"] --> GW["本地 Agent Gateway"]
    OP["人工 HIL 与控制权切换"] --> GW
    GW --> BR["隔离 Environment Bridge"]
    BR --> INF["云端 Rollout Engine"]
    INF --> RTC["边缘 RTC 动作块调度"]
    RTC --> SAFE["控制版本检查与关节安全门"]
    GW --> SAFE
    SAFE --> ACT["持久化记录后执行"]
    ACT --> CAM
    GW --> Q["独立 FIFO 轨迹上传"]
    Q --> REP["Replay Engine：质量与任务分层"]
    REP --> LE["异步 Policy Learner"]
    LE --> PUB["新策略版本"]
    PUB --> INF
```

论文表1定义同单位的 D-DoF 绝对目标块和执行记录；真机是双臂14DoF、三路 RealSense RGB（顶视和左右腕），默认控制30Hz。文中硬件 SDK 段的13.06–13.69ms软件 dispatch 延迟、网络 E2E、策略计算与电机内环是不同测量量。架构支持多种形态的接口，但论文只实测 Dexmal Mirror。

## 评测与对比

表 3 的 Dexmal Mirror 结果：Table30 V2 的 10 项平均自主成功率 95.0%，16 项合计平均 93.1%（含前 10 项）；相对迭代离线 SFT + HG-DAgger 的后训练墙钟缩短 3.9–8.3 倍。

### 原文补充核对

| 实验 | 精确口径 |
|---|---|
| 16项单任务（Table 3） | 每任务独立后训练策略，20冻结无人工回合，298/320 = 93.125%；10项Table30 V2 190/200 = 95.0%，其余108/120 = 90.0%。 |
| 三工作流（Table 4） | 同初始化、相同硬件；在线 HIL 每任务4h（采集训练重叠），迭代 SFT+HG-DAgger 15.5–33h（采集8h）；周转3.9–8.3倍、操作员采集2倍。每任务每方法一次训练，20最终评测。插笔55→80%、托盘80→100%、解鞋带30→40%。不是 GPU throughput 8.3倍，也不是16项均4h。 |
| 1/4/8/16台并发 | 取书打开任务最终50/70/80/90%，每点10回合；匹配训练 update 数，不保证匹配总机器人小时。 |
| 跨机器人 | 四任务共享DM0.5训练机87.5%、留出同型号81.25%；另一个 π0.5 装袋实验四台467轨迹、484291样本，训练机9/10、留出8/10。 |
| 持续学习 | 另一独立离线起点，原/新回放30/70%，旧任务87.5→85%、新增4任务77.5%，每任务10次。 |
| 系统压力 | 16H200、16远端Gateway，推理卡5→1后吞吐97.06→131.95样本/s但客户端中位E2E 229→1807ms，单worker推理约113ms；4 Gateway 依次下线45s/重启，云训练200步不断。 |


表 3 的 16 项是 Table30 V2 的 10 项加团队自设的 6 项，并非两个互斥集合。通常每任务以单次训练所得冻结策略做 20 次无人工干预的真机回合，人工辅助、停机、超时计失败。表 7 的 16 客户端条件中，推理 GPU 由 5 减为 1 后训练吞吐 97.06→131.95 样本/秒，但客户端端到端中位延迟 0.229→1.807 秒：可训练得更快、控制响应却更慢。

## 结论

**把执行、采集和更新放到各自的循环里，再分别衡量训练周转与机器人响应。**

1. 对照迭代离线微调时，同时登记后训练墙钟时间和操作员投入，让人工接管与纠错的成本可见。
2. 对冻结策略单独做无干预评测，把人工辅助、停机和超时计入失败。汇总表 3 时，16 项已经包含 Table30 V2 的 10 项。
3. 扩容时并报训练样本吞吐与客户端端到端延迟。表 7 的 16 客户端配置将推理卡从 5 张减至 1 张后，训练吞吐增加，客户端延迟中位数从 0.229 秒升至 1.807 秒。

## 工程实践

先固定评测任务与对照配置，分别保存策略和执行环境版本，再按论文的统计口径对照数据。

2026-12-25 更新：官方[GitHub 仓库](https://github.com/dexmal/dexloop)已提供项目站和[五张结果表 CSV](https://github.com/dexmal/dexloop/tree/58cb7016e4fec91f6200fb99d85fa418eb8c4b42/site/assets/data)（Table 3–7），含结果范围、分母、工作流耗时和报告哈希；表3/4成功次数由报告比例和20分母换算，不是逐回合原始记录。可用 CSV 复核均值与周转倍率。网页 3D workbench 是预录视频展示而非实机推理；本仓不把网站源码填作机器人训练代码链接。详见[仓库归档](../../sources/repos/dexloop-website.md)。

## 源码运行时序图

**不适用**。截至 2026-12-25，官方公开代码只实现网站、录制视频、汇总表格和网站检查，未提供 Gateway/Bridge/Rollout/Replay/Learner 的可运行训练与部署入口或策略权重。[DexLoop 项目页](https://dexmal.github.io/dexloop/)

## 局限

自主成功率指后训练评测，不等于采数无需操作员；1–16 台并发和故障注入连续训练也不等于安全失效率认证。

## 关联页面

- [Robot Learning Data Pipelines](../methods/robot-learning-data-pipelines.md)
- [Hil Hybrid Imitation Learning](../methods/hil-hybrid-imitation-learning.md)

## 参考来源

- [原文核对记录](../../sources/papers/paper-dexloop.md)
- [官方项目页核对](../../sources/sites/dexloop.md)
- [官方网站仓库及 CSV 核对](../../sources/repos/dexloop-website.md)

## 推荐继续阅读

- 对照表 3 的冻结策略评测与表 7 的共享推理配置。[作者原文 v1](https://arxiv.org/abs/2612.29272v1)
