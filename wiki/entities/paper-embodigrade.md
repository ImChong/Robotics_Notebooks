---
type: entity
tags: [paper, benchmark, embodied-ai, manipulation, generalization, robot-use-agent]
status: complete
updated: 2026-12-25
project_id: embodigrade
arxiv: "2612.34004"
dataset: https://huggingface.co/datasets/meituan-longcat/EmbodiGrade
code: https://github.com/meituan-longcat/EmbodiGrade
project: https://meituan-longcat.github.io/EmbodiGrade/
institutions:
  - meituan
  - buaa
summary: "EmbodiGrade 在十个受控维度比较机器人泛化，用任务图、安全与轨迹质量区分做成和做好；已评测的零样本桌面工作是仿真，真机结果来自独立少样本子集。"
original:
  - ../../sources/papers/embodigrade-official-report.md
  - ../../sources/repos/meituan-longcat-embodigrade.md
sources:
  - ../../sources/papers/embodigrade-official-report.md
  - ../../sources/repos/meituan-longcat-embodigrade.md
  - ../../sources/datasets/embodigrade.md
related:
  - ../methods/embodied-agent-benchmarking.md
  - ../methods/agent-tool-use-interface.md
  - ../queries/embodied-eval-benchmark-selection-loop.md
---

# EmbodiGrade: Benchmarking Embodied Generalization from Lab Skills to Real-World Works · 从实验室技能到真实工作任务的具身泛化基准

## 一句话定义

**EmbodiGrade** 是美团 LongCat 与北京航空航天大学的双臂操作评测：用单技能和组合工作任务分开检验泛化，再把**任务完成、过程安全和执行效率**分开计分。论文中的 **Real** 桌面任务是取材自真实工作的**仿真任务**；真机结果另用双 ARX X5 少样本子集。

## 英文缩写速查

| 缩写 | 英文全称 | 本文含义 |
| --- | --- | --- |
| GRADE | Generalization Readiness Assessment for Deployable Embodied Intelligence | 基准名称的后半部分 |
| RUA | Robot-Use Agent | 通过工具接口观测和调用机器人动作的智能体 |
| MCP | Model Context Protocol | 零样本智能体接机器人工具的协议 |
| SR / PS | Success Rate / Progress Score | 完整成功率 / 任务图部分进度 |
| IWDE | Inertia-Weighted Displacement Error | 更重视专家动作发生变化时的开环位移误差 |
| ICL | In-Context Learning | 测试时看示范、不更新权重；本次未发布 |

## 版本与公开范围（2026-12-25 复核）

新增正式 [arXiv:2612.34004v1](https://arxiv.org/abs/2612.34004)，与此前已通读的41页作者 PDF 去除 arXiv 页边标和空白后全文提取文本一致。两条公开代码分支在12月24日仅 README/CITATION.cff 链接元数据更新，实际训练、评测运行代码未改；保留旧提交和最新固定版本的关系，而非视作新算法发布。HF 数据仍为同一 revision `2b61a2ce`：实际目录可查60个技能与50个桌面任务，另50个移动操作任务和 ICL 尚未发布。当前公开 README 明确安全评分代码仍待发布，不能把论文的 Qwen 复核评分当成可直接运行模块。

| HF 公开录制数据（逐 split metadata 核验） | Episode 数 |
| --- | ---: |
| Dual-YAM sim/train、sim/eval | 950 / 740 |
| ARX X5 real/train | 210 |
| ARX X5 real/eval：position、object、action_direction、action_leftright | 210 / 120 / 80 / 210 |
| 合计 | 2,520 |

真机公开回放录制用于开环评分，并不等于17个闭环任务均有公开部署评测入口。数据包、资产和模型权重按不同许可处理，详见[数据归档](../../sources/datasets/embodigrade.md)。

## 为什么重要

同一策略会拿杯子，不代表能完成备茶、分装和收尾。EmbodiGrade 用**成对布局**定位原因：同一任务尽量只改位置、物体、指令、背景、外观、相机、机器人本体、初始状态、本体噪声或动作。比如，还是原来的碗和盘子，把「把碗放上去」改成「把碗倒扣再放」；这测的是新动作，不只是视觉适应。

## 核心机制与流程

```mermaid
flowchart LR
    A["真实工作分类 / 任务描述"] --> B["RoboSyth 作者：场景、指令、任务图"]
    B --> C["求解器：特权状态与运动规划"]
    C --> D["从初态回放，由审核者核对"]
    D --> E["评测版：隐藏物体真值和评分逻辑"]
    E --> F["零样本工具交互 / 少样本策略滚动"]
    F --> G["成功、进度、过程安全、执行质量"]
    E --> H["专家数据上算开环 IWDE"]
    H --> I["与闭环指标比较排序"]
    G --> I
```

- **任务图**：步骤完成后可以保留进度；目标须在结束仍满足；约束贯穿全程。不是所有动作都需要按同一顺序。代理调用 `done` 不等于通过任务图。
- **安全独立计分**：仿真状态先找候选事件，Qwen3.8-27B 结合指令、测量值和三个同步视角复核。按严重度每次扣 50/20/10，最低 0。无确认事件可得 100 即使任务失败，所以单看安全分不足以评价可部署性。
- **IWDE**（附录 B.4）：用录制的专家观测而非模型自己的滚动。每 10 帧预测一次，用正运动学比较两臂末端位移、旋转和夹爪变化；权重来自专家实际动作偏离前两帧常速度外推的程度。它重视抓、停、倒等转折，**不是**估计机械惯量或安全性。

## 评测规模与结果

| 口径 | 规模和作者报告 |
| --- | --- |
| 零样本仿真 | **110 项公开并进入主结果**：60 个 Lab 单技能、50 个 Real 桌面工作；另 50 个移动操作列在 160 项设计中，尚未公开。Lab / 桌面各允许 100 / 300 次有效 `move`。表 2 GPT-6.2 Astra 93.3% / 34.0%，按 Lab 30% + 桌面 70% 得 51.8% SR；不是 110 项等权，也不是官网另乘安全分的排名分。 |
| 零样本安全（仿真） | 11 个模型共 1,210 回合，其中 453 个成功。项目页称成功回合仍有 **28.7%** 被扣安全分；不是 28.7% 真机发生事故。墙钟时间含 API 等待，仿真暂停等待决策，不能当作真机实时能力。 |
| 少样本仿真 | 95 项训练任务各 10 条人工示范（950 条）；总计 578 项、2,421 布局、每布局 3 个种子，共 7,263 回合/模型。VPP2 50.6%、G0.5 45.8%、π0.5 43.3%；VPP2 对 G0.5 的配对区间 **−0.2 至 +9.4 个百分点**。VPP2 在新动作列 18.2%，剔除曾在其他物体上演示过的动作后，66 项真正未演示动作上为 15.7%。 |
| 少样本真机 | 双 ARX X5：210 条训练示范、620 条留出开环轨迹；17 个闭环任务，每个 5 次。8 个模型中，π0.5 55.3%、G0.5 45.9%；同批模型仿真和真机闭环成功率的 Pearson r 为 **0.93**，不是成功率，也不是任意平台能迁移。论文的 30 Hz 指动作执行，不是每秒 30 次模型调用。 |

论文 §5 还用基准比较了预训练策略：在该设置下，学习视觉动态比仅加入人类动作轨迹更有利，联合监督的 IWDE 更低。20,000 小时是混合人类和机器人数据的作者实验，不是公开基准的训练集大小或已经验证的真机收益。

## 开环与闭环评测对比

在仿真同域的 10 个模型中，IWDE 平均名次与闭环成功率的相关系数为 **0.90**。仅对运动手臂计算的平均绝对误差（MAE）同为 0.90，全臂 MAE 为 0.81。

在参加仿真和真机评测的 8 个模型中，仿真开环与真机闭环的相关系数为 **0.98**，真机同域为 0.97，真机开环与仿真闭环为 0.87。解读这些相关系数时需保留对应的模型组和评测任务。

## 结论

EmbodiGrade 用受控变量定位泛化失败，并用真机闭环评测检验仿真和开环指标在相应任务上的参考价值。

- 分列零样本 Lab 仿真、Real 桌面仿真和少样本真机结果，附上各自的任务范围。
- 单列训练中从未演示过的动作，比较模型时保留配对置信区间。
- 同时报成功率、任务进度和安全分，并复查成功回合中被扣安全分的轨迹。
- 用开环指标初筛候选，再在目标硬件上做闭环评测，核对任务成功率和过程安全。

## 源码运行时序图

公开零样本路径：[CLI](https://github.com/meituan-longcat/EmbodiGrade/blob/f1f3e6e42b5c0063a9f69abb9dd43494dfea1e44/tools/eval/cli.py) → [评测 worker](https://github.com/meituan-longcat/EmbodiGrade/blob/f1f3e6e42b5c0063a9f69abb9dd43494dfea1e44/tools/eval/run/worker.py) → [RobotTools](https://github.com/meituan-longcat/EmbodiGrade/blob/f1f3e6e42b5c0063a9f69abb9dd43494dfea1e44/sim/utils/tools.py)。这是发布版软件流程，不是实际跑出的延迟。

```mermaid
sequenceDiagram
    autonumber
    participant A as RUA / 外部策略
    participant W as 工具会话 / worker
    participant S as 仿真与评分图
    participant L as 轨迹记录
    W->>S: 加载任务与场景，重置
    W-->>A: 指令、参考图（可选）与预算
    loop 直到成功、主动结束或预算耗尽
        A->>W: MCP 或 WebSocket 工具调用
        alt 观测或运动学查询
            W-->>A: 请求的相机图像、状态或规划结果
        else 接受 move
            W->>S: 执行关节目标并推进仿真
            S-->>W: 新状态与评分检查结果
            W-->>A: 工具反馈，不揭示真值评分
        end
        W->>L: 记录调用和执行证据
    end
    W->>S: 最终保持与结算
    W->>L: 输出成功、进度与回放
```

## 工程实践

1. 先从 `master` 的单任务**参考轨迹回放**验收场景、评分图和终态保持，再接自己的模型；把 seed、任务、工具权限、move 预算和日志固定。只有 `move` 触发外部动作推进，查询不消耗 move 预算；终态另做仿真保持。
2. 零样本使用 `master`（Newton）；少样本用 `few-shot`，闭环文档要求 PhysX/Isaac Sim。少样本开环客户端可以在 CPU 上接已有策略服务，不等于所有模型推理能在 CPU 或 8 GB GPU 上复跑。论文附录 B.2 与公开分支的仿真器表述不同，应记录自己使用的具体协议和版本。
3. 少样本优先比较「近/远位置」和「同物体新动作」，再看背景与噪声。开环先排雷；真机回归仍要单独测闭环和安全。公开代码不附作者训练权重。

## 局限与风险

- 未执行模型、仿真或真机。零样本 50 个移动任务和 ICL 是路线图内容，不视为发布；官网展示覆盖范围不等于可运行范围。
- 零样本仿真 IK/规划检查关节限制和自碰，不承诺场景无碰；评分复核存在误分类。不要把评分阈值复用为物理安全规范。
- 不混用论文主表的 110 项、附录 C.3 的较早 100 项，以及官网乘以安全分的榜单。相关性的样本是特定模型与任务，并非独立部署验证。

## 关联页面

- [具身智能体评测方法](../methods/embodied-agent-benchmarking.md)：固定交互预算、分开任务结果和失败轨迹。
- [智能体工具调用接口](../methods/agent-tool-use-interface.md)：显式隔离代理可见信息、动作和评分接口。
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md) 可用于对照策略成功率与真机校准两层评测。

## 参考来源

- [作者报告与证据索引](../../sources/papers/embodigrade-official-report.md)
- [两分支代码、数据和运行入口](../../sources/repos/meituan-longcat-embodigrade.md)
- [固定数据版本、目录和元数据](../../sources/datasets/embodigrade.md)

## 推荐继续阅读

- [项目页](https://meituan-longcat.github.io/EmbodiGrade/)：对照榜单、事件判断与公开状态。
- [原文 §4.2 和附录 B.4](https://arxiv.org/pdf/2612.34004v1)：对照实际对照组、均值名次与任务 bootstrap。
