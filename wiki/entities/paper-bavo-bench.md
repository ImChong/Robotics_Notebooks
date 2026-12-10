---
type: entity
tags: [paper, active-perception, occlusion, bimanual-manipulation, benchmark, point-cloud]
status: complete
project_id: bavo-bench
arxiv: "2609.37292"
project: "https://hcplab-sysu.github.io/BAVO-Bench/"
code: "https://github.com/HCPLab-SYSU/BAVO-Bench"
updated: 2026-12-10
original: ../../sources/papers/bavo_bench_arxiv_2609_37292.md
related:
  - ../tasks/bimanual-manipulation.md
  - ../methods/robot-visual-perception.md
  - ./paper-rethinking-active-perception.md
  - ../queries/embodied-eval-benchmark-selection-loop.md
  - ../queries/robot-perception-stack-selection-loop.md
summary: "BAVO-Bench 在操作过程中插入外部遮挡，将相机运动带来的可见性增益与任务成功分开计量。A-FAR 用底座坐标系彩色点云及仅训练时的未来运动监督，联合生成观察臂和操作臂动作。"
sources:
  - ../../sources/papers/bavo_bench_arxiv_2609_37292.md
---

# BAVO-Bench：机器人操作中的主动视觉遮挡恢复（Recovering the View: Benchmarking Physical Active Vision for Occlusion Recovery in Robotic Manipulation）

Kaijun Luo 等（中山大学、电子科技大学、鹏城实验室、X-Era AI Lab），[arXiv:2609.37292v2](https://arxiv.org/abs/2609.37292v2)，2026-11-25 修订。

## 一句话定义

操作过程中，唯一的主动 RGB-D 相机视线被挡住时，分别测机器人能否靠挪相机看回目标，以及它能否用新观测接上动作并完成任务。

## 英文缩写速查

| 缩写 | 英文全称 | 本文含义 |
|---|---|---|
| BAVO | Bimanual Active Vision under Occlusion | 双臂操作的主动视觉遮挡基准 |
| A-FAR | Active Future-Aware Recovery | 联合控制观察与操作的策略 |
| CVG | Camera-attributable Visibility Gain | 相对事件起始冻结相机的可见性增益 |
| SR / TPS | Success Rate / Task Progress Score | 完整任务成功率／最深里程碑占五阶段的平均比例 |

## 为什么重要

**看回来与做成功是不同的验收项。** 仿真随机遮挡下，A-FAR 与单次多任务微调的 π0.5 获得相近的 CVG（34.77% 对 34.42%），但完整任务成功率为 20.3% 对 4.0%。这是表 1、2 跨五任务的对照，不是单回合的因果结论，也不表示两模型看到了相同内容、相同清晰程度或在相同时刻恢复。

## 核心原理

### 基准与指标

在 AV-ALOHA/MuJoCo 上设置方块交接、叠块、抽屉收纳、滑动取物和簸箕清扫。两条臂操作，第三条臂上的 RGB-D 是策略唯一视觉输入；25 Hz、500 步上限，关节目标控制的本体与动作各 21 维。每项五个里程碑；到达 M5 算成功，TPS 保留本回合最深进度。

- **Clean** 不加基准挡板；**Stage** 从初始遮挡开始，随后随预设里程碑切换两次。五项任务各收集 100 条 Stage VR 示教，训练后按同一检查点跨条件评估。
- **Random-time** 同样有初始遮挡，再从预设时间窗采样最多六次后续干预；时刻不依赖任务进度，但遮挡对象随当前阶段选取。不只改时序，也可能增加频次。每次放置后挡板保持静止到下一次干预。
- **CVG**：对同一仿真物理状态，比较真实相机位姿与事件开始时冻结相机的位姿。各自用有挡板目标像素数除以移走挡板时的目标像素数（分母为零置零），再取两者差。完整窗口为 60 步（2.4 秒），提前结束的不补齐；先在回合内平均有效事件，再跨回合聚合。反事实渲染只供评估，不传给策略。
- **读数示例（假设）**：同一状态下，当前相机看到 60/100、冻结相机看到 20/100，单步贡献是 +40 个百分点；仅凭这一步无法判断下一次夹取能否成功。论文的 Joint 是逐任务把 SR 与 CVG 相乘再平均，而不是两项宏平均直接相乘或估计单回合条件成功率。

### A-FAR

把移动相机的 RGB-D 反投影，经标定与观察臂正运动学变换到同一个底座坐标系，裁剪并采样 256 个 XYZRGB 点；用 PointNet 和空间自注意力编码遮挡物与目标关系。点特征与本体状态一起条件化 ManiFlow 的 DiT-X，生成相机臂和操作臂的动作块。训练时用冻结的 OpenD4RT 对示教离线生成未来点位移目标，再用示教动作作为条件训练辅助运动头；本体嵌入按窗口以 0.15 概率遮蔽。推理不取未来帧，不运行教师或辅助运动头，也不再遮蔽本体状态。底座对齐减少运动相机引入的坐标变化，并不等于维护跨时刻的全局三维地图。

```mermaid
flowchart LR
    A["当前 RGB-D 及相机臂位姿"] --> B["底座坐标系点云"]
    B --> C["PointNet 和空间注意力"]
    C --> D["DiT-X：联同本体状态生成动作块"]
    D --> E["观察臂换视点，操作臂接续任务"]
    E --> A
    F["离线示教片段"] --> G["OpenD4RT 未来点位移"]
    G -. 仅训练监督 .-> H["辅助运动头"]
    C -. 仅训练 .-> H
```

## 评测与对比

| 场景 | A-FAR | 对照和含义 |
|---|---|---|
| 仿真 Clean / Stage / Random-time SR | 50.0% / 69.7% / 20.3% | 仿真五任务宏平均；每检查点、任务、条件 20 回合。A-FAR、ACT、ManiFlow 三种子，π0.5 单次多任务微调；Stage 与训练分布相配，超过 Clean 不能解释成遮挡有益 |
| Random-time CVG / SR | 34.77% / 20.3% | π0.5 为 34.42% / 4.0%；表 2 的 Joint 为 7.35% 对 1.41% |
| 真机 Stage SR | 73.3%（22/30） | 最强对照 π0.5 为 43.3%（13/30）；CamBot 相机臂与 Piper 操作臂，按钮／辣椒／清洁架各 10 次评估，人工按阶段放挡板 |
| 真机 Clean SR | 66.7%（20/30） | 与真机 Stage 分列；真机未评估 Random-time，也未报告仿真式 CVG |

- **方法对比边界**：随机遮挡下 A-FAR 与 π0.5 的可见性增益（CVG）接近（34.77% 对 34.42%），但完整任务成功率分别为 20.3% 对 4.0%，说明单独衡量视点恢复不足以替代后续操作闭环验收；与仅评测主动找证据后问答的工作（如[用冻结 VLM 重新审视主动感知](./paper-rethinking-active-perception.md)）相比，BAVO-Bench 进一步追踪遮挡解除后的连续动作里程碑。

## 结论

**物理遮挡下的主动视觉必须把「看回来（CVG）」与「接上操作完成任务（SR / TPS）」分开验收。**

1. **可见性恢复不等于任务完成** — 应同步报告 CVG、阶段里程碑（TPS）与完整任务成功率（SR），以及被提前终止截断的无效窗口数量。
2. **底座对齐降低视角漂移而非建全局地图** — 将运动相机 RGB-D 变换到底座坐标系配合仅训练期未来位移监督，可改善双臂协同恢复，但推理阶段不维护全局三维地图。
3. **严格区分评测协议与真机迁移** — Stage 与 Random-time 遮挡及单操作臂真机结果不可混并；公开仓库仅提供基准环境与示教接口，不含 A-FAR 训练代码与权重。

## 源码运行时序图

**不适用**：官方仓 `HCPLab-SYSU/BAVO-Bench` 截至本次核查为空仓库（0 文件），尚无可运行基准脚本。

## 工程实践

把故障记录拆成三项：遮挡解除所需时间和视线恢复质量；解除后是否接上下一个操作里程碑；完整任务是否通过。报告干预时间／次数、有效窗口和被排除窗口，避免把提前终止的样本悄悄混入对照。

[官方代码固定版本](https://github.com/HCPLab-SYSU/BAVO-Bench/tree/5522ac7031a2978ad603282fc8bd8585364d844e) 注册五任务 × 三条件的 Gymnasium 环境，包含 MJCF、遥操作工具、示教转换与反事实可见性评估；[README](https://github.com/HCPLab-SYSU/BAVO-Bench/blob/5522ac7031a2978ad603282fc8bd8585364d844e/README.md) 链接五个 Stage 仿真数据集。仓库根代码采用 MIT，引用资产另见各自许可。以下是公开方块交接 Random 环境的调用链，不是 A-FAR 私有训练或部署时序：

```mermaid
sequenceDiagram
    participant P as 外部策略或驱动程序
    participant E as Gym 方块交接 Random 环境
    participant M as MuJoCo
    participant T as CVG 记录器（启用时）
    P->>E: reset(seed)
    E->>M: 初始化任务，采样时刻并放置挡板
    E->>T: 开启首个事件，记录起始相机位姿
    E-->>P: RGB-D、本体观测与评估信息
    loop env.step(action)
        P->>E: 关节目标
        E->>M: 插值执行，推进物理并更新里程碑
        alt 触发且放置成功
            E->>M: 根据当前目标重置挡板
            E->>T: 开启新可见性事件
        else 无新事件
            E->>T: 采样当前事件的可见性
            T->>M: 在同一场景状态下做成对渲染
        end
        E-->>P: 新观测、进度与终止标记
    end
```

本地冒烟：MuJoCo 3.5.0 在 EGL 下分别重置方块交接的三种条件并各推进两步，拿到 64×64 RGB 和 21 维动作接口；确认 Random 初始化记录了 1 个尚未完成窗口的 CVG 事件。不代表跑通完整回合、复现表格或验证真机。

## 局限与风险

- 论文第 E 节指出，单块准静态遮挡物不能代表移动人员、多障碍物或自由形状。15 步开环执行片段下，交接、叠块等精细对位对随机打断仍敏感。
- 本次没有找到作者公开的 A-FAR 训练入口、权重或真机控制实现。不把已发布的基准环境当作论文策略开箱复现，也不把模拟双臂操作和真机单操作臂的结果合并。

## 关联页面

- [双臂协调操作](../tasks/bimanual-manipulation.md)：复用桌面双臂任务和交接里程碑。
- [机器人视觉感知](../methods/robot-visual-perception.md)：相机标定与几何观测进入闭环。
- [用冻结 VLM 重新审视主动感知](./paper-rethinking-active-perception.md)：该工作主要评估找证据后能否回答，本节点另测动作执行是否成功。
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md)：对照第三层策略成功率评测与遮挡反事实可见性（CVG）分账。
- [机器人视觉感知栈选型闭环](../queries/robot-perception-stack-selection-loop.md)：对照主动 RGB-D 感知的底座坐标对齐与下游操作策略消费边界。

## 参考来源

- [原文、项目与代码核对记录](../../sources/papers/bavo_bench_arxiv_2609_37292.md)。
- [论文 v2 HTML](https://arxiv.org/html/2609.37292v2)：§3、表 1–5、附录 A–E；[官方项目演示](https://hcplab-sysu.github.io/BAVO-Bench/)。

## 推荐继续阅读

先用论文附录 A 核对遮挡协议与 CVG 聚合，再对照附录 D 区分仿真和实际相机臂的条件；最后用 [Gym 环境入口](https://github.com/HCPLab-SYSU/BAVO-Bench/blob/5522ac7031a2978ad603282fc8bd8585364d844e/bavo_bench/__init__.py) 定位验证任务。
