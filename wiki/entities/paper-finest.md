---
type: entity
status: complete
tags: [paper, benchmark, assembly, force-control, imitation-learning]
project_id: finest
arxiv: "2612.04960"
project: "https://awilekong.github.io/FINEST-Paper/"
code: "https://github.com/Awilekong/FINEST"
updated: 2026-12-08
original:
  - ../../sources/papers/finest_arxiv_2612_04960.md
sources:
  - ../../sources/papers/finest_arxiv_2612_04960.md
  - ../../sources/sites/finest.md
  - ../../sources/repos/finest.md
related:
  - ../methods/tactile-impedance-control.md
  - ../methods/imitation-learning.md
  - ../queries/embodied-eval-benchmark-selection-loop.md
summary: "FINEST 用十种亚毫米插入任务，分别改变示范中的接触纠偏和执行时的腕部力矩反馈，测清两者对装配成功率的贡献。"
---

# FINEST：探索式示范与力反馈的亚毫米机器人插入基准（A Benchmark for Submillimeter Robotic Insertion with Exploratory Demonstrations and Force Feedback）

Pengwei Zhang、Weigang Xue 等；中国科学院自动化研究所、中国科学院大学、中关村学院、浙江大学、北京理工大学、广汽集团。2026-12-03，[arXiv:2612.04960v1](https://arxiv.org/abs/2612.04960v1)。

## 一句话定义

FINEST 是可调几何、配合间隙及观测模态的插入基准，让示范提供接触纠偏的经验，再独立比较腕部力反馈有无的影响。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| FINEST | Force-aware INsertion with Exploratory Search Trajectories | 基准及轨迹生成方案 |
| F/T | Force/Torque | 腕部六轴力与力矩观测 |
| ACT | Action Chunking with Transformers | 模仿学习对照之一 |
| OSC | Operational Space Control | 执行末端增量位姿的底层控制 |

## 为什么重要

名义位姿附近的直插演示很容易成功，但真实工位一旦存在残余偏差，策略需要先探测、校正，必要时退出再试。训练时看过何种示范，与执行时是否有接触反馈，是两个可独立验证的变量。

## 核心原理与方法

```mermaid
flowchart LR
  A["几何、间隙与抓持起始状态"] --> B["向专家目标位姿观测注入回合内固定偏差"]
  B --> C["力感知 RL 专家闭环试插"]
  C --> D["保留成功回合及其中的探测、校正、退出与重试"]
  D --> E["等示范预算训练单任务模仿策略"]
  E --> F["以视觉、本体状态和可选腕部力矩观测执行"]
  F --> G["独立统计插入成功与接触负载"]
```

- 十项任务分为规则销孔、电气连接器、充电插头和齿轮装配四组。实验只测插入：零件已被夹牢，末端从目标上方开始。
- 向专家的目标位姿观测注入随机平移和旋转偏差，同一回合内保持不变；纠偏来自接触互动，而非预编脚本。语料报告 7,500 条成功轨迹，包含回合内局部失败，但不是失败回合的完整集合。
- 论文策略统一使用末端增量位姿；仿真评测给定 50 Hz 策略周期和 500 Hz 底层 OSC。启用腕部 F/T 的方案还滤波处理信号；这是测量输入，不等于策略直接输出目标接触力。

## 源码运行时序图

源码在 [bbdb5e2](https://github.com/Awilekong/FINEST/tree/bbdb5e2bd195f8e58ed43138a3cea207394fc19c) 固定。下图是官方 RL 专家训练入口，不是论文的真机部署链。

```mermaid
sequenceDiagram
  autonumber
  participant U as 调用者
  participant CLI as script.rl.train
  participant C as compose_profile
  participant B as SB3 或 MJLab 后端
  U->>CLI: 提交任务训练 YAML
  CLI->>C: 合成并校验 train 配置
  C-->>CLI: 返回任务 profile 与参数
  alt --resolve 或 --dry-run
    CLI-->>U: 输出配置或后端选择，不训练
  else SB3
    CLI->>B: structure_single_arm_config 后调用 train
  else MJLab
    CLI->>B: 解析配置并调用 train_from_config
  end
```

## 工程实践

- 先用作者 README 的 `python -m script.rl.train --config config/regular_insert/sb3/default/train.yaml --resolve` 验证 profile。专家采集入口为 `script/collect_data.py`，统一策略评测入口为 `script/eval_policy.py`；实际收集或评估仍取决于后端、策略服务及自备检查点。
- 重点核查间隙口径：论文销孔主表是 0.5 mm **单边**；仓库维护配置中七种 V3 资产的 0.5 mm 标称值是**总尺寸差**，等效单边 0.25 mm。不要只凭配置名复刻论文工况。
- 公开仓库为 MIT（第三方资产单列许可），包含 MuJoCo/MJLab 仿真、专家训练、采集与策略评估工具；项目页数据仍待发布，仓库未附训练检查点或真机部署栈。本次核对代码，未训练或上机。

## 评测与对比

| 论文口径 | 结果与边界 |
|---|---|
| 表 III，10 项仿真任务 | 相同 100 条示范／任务／条件，3 个训练种子、各 100 回合；π₀.₅ 由 15.5% 到 72.3%，其余四种策略也提高。每项任务独立训练，不是一个通用检查点。 |
| 表 V，Flexiv Rizon 4s 上 3 项任务 | ACT 每任务每配置 20 回合；直接示范／无 F/T 为 16.7%，直接示范／有 F/T 为 23.3%，探索示范／无 F/T 为 51.7%，探索示范／有 F/T 为 66.7%。这是同一真机协议的四格消融，不是只在仿真训练后直接上机。 |

## 局限与风险

已抓持条件排除了抓取、搬运和交接失败；真实对照只有三项任务和一个平台，不能外推为整线节拍、批量良率或任意插接件泛化。先对齐观测标定、间隙量法、坐标和控制频率，再比较训练变体。

## 结论

探索示范和执行期 F/T 在本文工况下互补，不能只用「多加一个传感器」来解释所有提升。

- 分开验收名义对准和残余偏差下的纠偏。
- 同预算比较示范设计，并独立对照腕部反馈。
- 同时报告成功、接触负载与未覆盖的工序，不混用单边和总间隙。

## 关联页面

- [触觉与阻抗控制](../methods/tactile-impedance-control.md)：对照测量力作策略输入与直接跟踪目标力的不同接口。
- [模仿学习](../methods/imitation-learning.md)：对照示范覆盖与执行分布偏差。
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md)：归入第三层任务成功率与第四层真机四格消融对照，区分接触负载与配合间隙口径。

## 参考来源

- [论文核对记录](../../sources/papers/finest_arxiv_2612_04960.md)
- [官方项目页核对](../../sources/sites/finest.md)
- [官方仓库与版本核对](../../sources/repos/finest.md)

## 推荐继续阅读

- [官方研究设计和论文／代码口径差异](https://awilekong.github.io/FINEST/research_design.html)
