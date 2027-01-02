---
type: entity
tags:
  - paper
  - control
  - qp
  - constraints
  - wbc
  - stanford
status: complete
updated: 2027-01-02
arxiv: "2609.19080"
code: https://github.com/StanfordASL/elastiqp
related:
  - ../concepts/whole-body-control.md
  - ../methods/trajectory-optimization.md
  - ../tasks/locomotion.md
  - ./paper-wave-go.md
  - ../overview/constraint-control-11-papers-technology-map.md
original: ../../sources/papers/elastiqp_arxiv_2609_19080.md
sources:
  - ../../sources/papers/elastiqp_arxiv_2609_19080.md
  - ../../sources/repos/elastiqp.md
  - ../../sources/blogs/wechat_embodied_station_11_papers_constraint_control_2026-09-20.md
summary: "ElastiQP（arXiv:2609.19080）：不等式约束带精确 L1 软化并折进凝聚 QP，等式动力学保持硬约束；不可行时违约集中到冲突不等式，微秒级控制循环仍返回控制量。"
authors:
  - "Daniel Morton"
  - "Jon Arrizabalaga"
  - "Zachary Manchester"
  - "Marco Pavone"
---

# ElastiQP：面向约束机器人控制的弹性 QP 求解器

**ElastiQP**（*ElastiQP: An Always-Feasible QP Solver for Constrained Robot Control*，[arXiv:2609.19080](https://arxiv.org/abs/2609.19080)，[代码](https://github.com/StanfordASL/elastiqp)）来自 [具身智能小站 11 篇盘点](../../sources/blogs/wechat_embodied_station_11_papers_constraint_control_2026-09-20.md)（2026-09-20）。

> 署名核对（2027-01-02）：[arXiv:2609.19080v1 作者元数据](https://arxiv.org/abs/2609.19080v1)；论文标题与本节点或对应原文归档核对一致。机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

**不等式约束带精确 L1 软化并折进凝聚 QP，等式动力学保持硬约束；不可行时违约集中到冲突不等式，微秒级控制循环仍返回控制量。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| QP | Quadratic Programming | 二次规划 |
| WBC | Whole-Body Control | 全身控制 |
| L1 | L1 Penalty | 不等式软约束惩罚 |
| ASL | Autonomous Systems Lab | Stanford 自主系统实验室 |

## 为什么重要

- 真实系统常同时遇到碰撞、安全、动力学与任务约束；传统 QP 不可行即停摆，外层启发式降级难解释。
- 开源结论：**已开源**（步骤 2.5，2026-09-20）。
- 与 [11 篇技术地图](../overview/constraint-control-11-papers-technology-map.md) 中同类工作可横向对照。

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2609.19080](https://arxiv.org/abs/2609.19080) |
| **开源** | **已开源** |
| **要点** | 每个不等式约束精确 L1 惩罚；等式硬约束；消元把松弛变量折进凝聚系统；违约位置与幅度可解释。 |
| **文内指标** | 机器人控制基准微秒级求解；不可行时违约限制在冲突不等式；速度最高比最佳替代快 40×（作者报告）。 |

### 求解流程

```mermaid
flowchart TD
    Q["硬等式 + 逐行加权软不等式"] --> C["消去显式松弛量，构造固定规模凝聚问题"]
    C --> W["更新活跃集：不活跃、紧约束、饱和"]
    W --> K["重用或更新凝聚系统的分解"]
    K --> R["恢复原变量，检查残差与违约"]
```

## 源码运行时序图

按 [StanfordASL 仓库的 C++ 重复求解示例](https://github.com/StanfordASL/elastiqp#c) 对齐；约束是求解器输入，不是独立的运行时服务。

```mermaid
sequenceDiagram
    autonumber
    participant Ctrl as 上层控制循环
    participant EQ as elastiqp Solver
    Ctrl->>EQ: setup(Q, q, A, b, G, h, penalty)
    loop 重复求解
        Ctrl->>EQ: set_q / set_h / set_b
        Ctrl->>EQ: solve()
        EQ-->>Ctrl: Solution
        Ctrl->>Ctrl: 按部署规则检查解与约束违约
    end
```

- 纸面测试和实际控制要分别记录求解耗时与控制周期。若使用热启动，还应单测约束突变和接触切换后的冷启动路径。

## 实验与评测

- 表 II–III 比较机械臂操作空间控制、双臂逆运动学和人形全身控制三类 QP 序列。人形全身控制在可行时，冷/热启动平均求解为 52/45 μs；构造不等式冲突时为 178/54 μs。对比 DAQP 引入显式 L1 松弛变量的 4175/2329 μs，须同时注明问题规模、求解容差和冷热启动。这是求解器计时，不是包含传感、建模、通信的整条实机环路时延。
- 表 IV 的人形冲突例中，ElastiQP 违反 1 行，L1 总违约 2.51，等式无穷范数残差约 10⁻⁸；DAQP-soft（L2）违反 28 行，L1 总违约 147。单例显示违约行为的差别，不证明任何冲突都只违反一行。
- 附录对比内点法与原始—对偶增广拉格朗日法：前者以对角修正消去松弛量；后者在饱和后转成线性罚项。两者都不是表 III 中最快的双活跃集版本。

## 局限与工程实践

“总可行”以硬等式本身一致为前提。即便解可下发，只要限扭、接触或碰撞约束被软化，也不能把数值可行等同于物理安全。有限罚权只有在达到相应硬问题的最优乘子阈值等条件时，才复现硬问题结果。部署前需要分级记录每项松弛量、等式残差和超时，并由独立安全逻辑决定降级或停止。本次未执行真机或复跑求解计时。

## 与其他工作对比

- 横向索引见 [11 篇技术地图](../overview/constraint-control-11-papers-technology-map.md)；与同 arXiv 节点不重复造页。

## 结论

**ElastiQP 把「始终可返回控制量」作为 QP 求解器第一设计目标，适合现有 QP 控制器替换求解器做对照。**

1. 开源边界：**已开源** — 以项目页实际链接为准（入库日 2026-09-20）。
2. 核心机制：每个不等式约束精确 L1 惩罚；等式硬约束；消元把松弛变量折进凝聚系统；违约位置与幅度可解释。…
3. 部署前核对任务协议与硬件条件，勿直接横比公众号摘录数字。

## 关联页面

- [whole-body-control](../concepts/whole-body-control.md)
- [trajectory-optimization](../methods/trajectory-optimization.md)
- [locomotion](../tasks/locomotion.md)
- [paper-wave-go](./paper-wave-go.md)

## 参考来源

- [ElastiQP: An Always-Feasible QP Solver for Constrained Robot Control（v1 全文）](https://arxiv.org/pdf/2609.19080v1)

- [elastiqp_arxiv_2609_19080.md](../../sources/papers/elastiqp_arxiv_2609_19080.md)
- [wechat_embodied_station_11_papers_constraint_control_2026-09-20.md](../../sources/blogs/wechat_embodied_station_11_papers_constraint_control_2026-09-20.md)
- [arXiv:2609.19080](https://arxiv.org/abs/2609.19080)

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2609.19080)
- [官方代码](https://github.com/StanfordASL/elastiqp)

