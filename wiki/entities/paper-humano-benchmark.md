---
type: entity
project_id: humano-benchmark
title: "HUMANO: A Large-Scale Benchmark for Generalist Humanoid Loco-Manipulation | 通用人形移动操作大规模基准"
arxiv: "2611.41337"
project: https://symbiosis-robotics.github.io/HUMANO/
code: https://github.com/Symbiosis-Robotics/HUMANO
venue: arXiv
tags: [paper, symbiosis-robotics, humanoid, benchmark, loco-manipulation, sim2real]
status: complete
updated: 2027-01-02
summary: "以统一 SONIC 动作接口比较六种策略，在 100 项人形任务上分别测 ID、七类 OOD、长程组合与初步虚实迁移。"
original:
  - ../../sources/papers/humano_arxiv_2611_41337.md
sources:
  - ../../sources/papers/humano_arxiv_2611_41337.md
  - ../../sources/repos/humano-benchmark.md
related:
  - ../tasks/loco-manipulation.md
  - ../methods/embodied-agent-benchmarking.md
  - ../queries/humanoid-loco-manipulation-benchmark-selection.md
  - ../queries/embodied-eval-benchmark-selection-loop.md
authors:
  - "Jiajun Fu"
  - "Shuanghao Bai"
  - "Youyi Kou"
  - "Changjing He"
  - "Baohua Yin"
  - "Hengtao Li"
  - "Jiacheng Liu"
  - "Peiyang Li"
  - "Yulong Wu"
  - "Zijian Yang"
  - "Qishen Wang"
  - "Mingyang Sun"
  - "Junyu Wu"
  - "Yao Mu"
  - "Badong Chen"
  - "Pengxiang Ding"
---

# HUMANO: A Large-Scale Benchmark for Generalist Humanoid Loco-Manipulation | 通用人形移动操作大规模基准

> 署名核对（2027-01-02）：[arXiv:2611.41337v1 作者元数据](https://arxiv.org/abs/2611.41337v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

HUMANO 让不同高层策略以统一的全身动作接口完成同一批仿真人形任务，分别衡量常规条件、分布变化、长程组合和条件决策。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| ID | In-Distribution | 训练任务的常规评估条件，回合与训练示范分开 |
| OOD | Out-of-Distribution | 固定任务目标及检查点，改变背景、视角等条件 |
| WBC | Whole-Body Control | 此处负责把 SONIC latent 解码成可执行全身控制命令 |
| VLA | Vision-Language-Action | 用视觉与语言等条件输出动作的策略 |

## 为什么重要

走到工作区、改变身体姿态和操作物体常在同一任务中发生。统一 SONIC 接口减少控制器不同带来的比较干扰；但也意味着结果有这个动作表达和执行链的前提，并不代表可跨硬件、户外地形或工业场景泛化。团队为共生知行（Symbiosis Robotics）。

## 核心机制与数据

- 100 项任务覆盖 Basic、Advanced、Spatial、Object、Movement、Goal、Long-Horizon、Conditional 八套件，使用 90 个室内场景和 2,000+ 物体资产。Spatial 与 Long-Horizon 各 20 项，其他各 10 项。
- MuJoCo 中以 PICO 遥操作记录动作和物理状态；离线在 Isaac Sim 回放，得到第一视角 RGB。每帧策略输入含图像及 43 个关节角与 3 维投影重力，语言条件策略另取指令。动作是 64 维**连续** SONIC latent 加左右手各 7 维绝对关节目标；手部状态顺序和动作顺序不同。
- 默认公开包含 5,000 条 ID 训练示范及 20,000 个评估回合配置（2,500 ID、17,500 OOD），初始状态和资源绑定固定。论文另述 30,000 条基于既有轨迹扩展的 OOD 演示，不是那 17,500 个评估回合，也不在默认训练包。关于这六类扩展，摘要与 §3.3 的描述不同；§3.3 明确把语言重写列入、初始机器人状态排除。七类 OOD **评估**条件仍包含两者。

```mermaid
flowchart LR
    A["PICO 全身遥操作"] --> B["MuJoCo 记录动作与物理状态"]
    B --> C["Isaac Sim 离线回放渲染"]
    B --> D["动作与状态记录"]
    C --> E["ID 示范训练套件策略"]
    D --> E
    F["固定 ID 和七类 OOD 初始配置"] --> G["闭环仿真与视觉渲染"]
    E --> G
    G --> H["任务判定、套件与条件等权汇总"]
```

## 源码运行时序图

以下对齐 `Symbiosis-Robotics/HUMANO @ 8632138` 的自定义策略与仿真评测入口（`baselines/examples/policy_adapter.py`）：

```mermaid
sequenceDiagram
    participant E as 评测器
    participant P as 策略服务
    participant A as 策略适配器
    participant S as 仿真与 SONIC
    E->>S: 载入冻结场景和初始状态
    E->>P: 重置回合状态
    P->>A: reset()
    loop 从当前观测请求动作块
        E->>P: RGB、关节角、重力与任务指令
        P->>A: predict(observation)
        A-->>P: 未归一化动作块
        P-->>E: 校验后的动作块
        E->>S: 按队列执行全身 latent 与手部目标
        S-->>E: 新观测与任务状态
    end
    E->>E: 汇总成功及回合完整性
```

## 评测与对比

| 设置 | 作者报告 | 应如何解读 |
|---|---|---|
| 主实验，表 2–3 | GR00T N1.7：ID 28.5%、OOD 20.0%；π0.5：23.9%、17.8% | 每套件独立训练的检查点，八套件等权；不是同一模型覆盖 100 项的分数 |
| Basic，表 5 | GR00T 单任务 40.4%，Basic 套件联合训练 21.6% | 对齐每任务示范预算；局部结果不能推广到所有模型 |
| 四项虚实迁移，表 7 | GR00T 平均仿真 72.5%、真机 45.0% | G1 + BrainCo Revo2；每任务单训，20 次仿真与 10 次真机，不是主基准的联合策略表现 |

## 工程实践

- 先取 Basic 的 `G1WholebodyGroundBoxPickTeleop` 任务，安装匹配仿真资产及固定的初始配置，用现行指南跑一条 ID 回合作为接通测试。同名任务可在其他套件出现，数据路径不可混用。历史 GR00T 微调示例已按旧提交固定，版本入口见归档。
- 对当前共享服务器与默认 7-DoF 手，适配器回传有限值 `float32 (40, 78)`；GR00T 原生路径按检查点配置。40 是默认预测长度，不等于每个请求执行的行数。比较时保持同一检查点、执行长度、动作频率与超时预算，检查回合是否完整，别把进程报错记成普通任务失败。
- 汇总先按任务，再按套件等权，最后按 OOD 条件等权。直接把 100 项均值作为榜单分数会把 Spatial 和 Long-Horizon 权重放大。

## 局限与风险

目前确认代码及任务数据公开；Per-Suite 基线权重、Joint Protocol 参考分数及权重仍待官方发布。室内仿真和少量真机任务不代表工作现场可靠性。此次只执行 CPU 合成协议测试，未运行模型、仿真或真机。

## 结论

HUMANO 适合在共享全身控制栈内区分分布变化、长程执行与多任务学习的失败，不能用单套件或单任务结果替代跨套件统一检查点或真机验收。

## 关联页面

- [移动操作](../tasks/loco-manipulation.md)
- [具身智能体评测](../methods/embodied-agent-benchmarking.md)
- [人形移动操作 Benchmark 选型](../queries/humanoid-loco-manipulation-benchmark-selection.md)
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md)：对照第三层策略成功率评测与第四层 sim↔real 校准。

## 参考来源

- [论文全文归档：arXiv v1](../../sources/papers/humano_arxiv_2611_41337.md)
- [版本化代码、数据与 GR00T 微调／评测入口](../../sources/repos/humano-benchmark.md)

## 推荐继续阅读

- [项目页及演示](https://symbiosis-robotics.github.io/HUMANO/)
