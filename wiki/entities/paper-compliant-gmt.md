---
type: entity
tags: [paper, humanoid, whole-body-control, compliant-control, motion-tracking, unitree-g1]
status: complete
updated: 2026-12-12
project_id: compliant-gmt-residual-reference-adaptation
arxiv: "2610.22119"
project: https://venki1899.github.io/c-gmt/
summary: "C-GMT 在冻结的通用运动跟踪器前加入残差参考适配器，以本体感知实现全身柔顺响应。"
related:
  - ./paper-gmt.md
  - ./paper-oclo-online-posture-compliant-loco-manipulation.md
  - ../concepts/whole-body-control.md
original:
  - ../../sources/papers/last500-inbound-health-20261212-192.md
sources:
  - ../../sources/papers/last500-inbound-health-20261212-192.md
  - ../../sources/papers/compliant_gmt_arxiv_2610_22119.md
  - ../../sources/sites/compliant-gmt.md
---

# Compliant GMT：残差参考适配的全身柔顺运动跟踪

## 一句话定义

**一句话定义**：C-GMT 为预训练通用运动跟踪器加入参考动作残差，使机器人在跟踪多样动作时对外力产生全身柔顺响应。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| C-GMT | Compliant General Motion Tracking | 柔顺通用运动跟踪框架 |
| GMT | General Motion Tracking | 通用运动跟踪 |
| IK | Inverse Kinematics | 逆运动学，用于教师的柔顺参考求解 |
| G1 | Unitree G1 humanoid robot | 真机实验平台 |

## 为什么重要

同一参考轨迹下分别记录未扰动跟踪和受扰后的任务可完成性。

## 流程总览

```mermaid
flowchart TD
    subgraph BASE["力鲁棒 GMT"]
        S1["SONIC 预训练跟踪器<br/>参考运动经编码器 + FSQ 量化为 universal motion token z"] --> S2["冻结运动编码器，微调解码器<br/>手部负载与持续外力扰动，按 clip 缩放力预算"]
    end
    subgraph TEACH["特权教师（训练期）"]
        T1["外力 F + 指令刚度 k"] --> T2["弹簧律 p_des = p_ref + F / k"]
        T2 --> T3["柔顺 IK：受力连杆位姿 &gt; 脚位 / 质心 &gt; 姿态正则"]
        T3 --> T4["柔顺参考运动"]
        T4 --> T5["仿真扫描筛选可行的力方向与刚度范围"]
    end
    subgraph ADAPT["残差适配器（学生）"]
        A1["10 步本体感知与历史动作 + token z + log k"] --> A2["MLP：残差头 Δz（64 维）+ 门控头 g + 辅助力预测头"]
        A2 --> A3["z' = z + g ⊙ Δz，死区 0.005 以下置零"]
    end
    S2 --> TEACH
    S2 --> ADAPT
    T4 -->|"蒸馏：匹配教师动作与 token"| A2
    A3 --> S3["冻结的力鲁棒 GMT 解码并执行"]
    S3 --> R["Unitree G1 关节指令"]
    U["运动片段 / 遥操作 / VLA"] --> S1
    K["运行时指令刚度 k"] --> A1
```

图依据：论文 §III（Fig.2）

## 核心机制

- **教师：** 使用真实接触力和指定刚度，经柔顺 IK 求出修正后的参考；冻结的抗力扰动跟踪器执行该参考。
- **学生：** 根据参考动作及本体感知历史预测参考残差，并通过动作匹配学习教师行为；部署时不依赖教师的真实接触力输入。
- **设计取舍：** 调整跟踪器的参考而非直接替换整个跟踪策略，试图保留预训练跟踪器的动作泛化能力，同时获得柔顺响应。

## 评测与局限

论文报告仿真与 G1 真机的跟踪精度、柔顺性、安全性和鲁棒性实验；项目页展示舞蹈、遥操作、插入与开门等场景，并演示可调刚度。演示不等于所有真实场景均经过量化验证。

截至 2026-10-27，项目页标注代码待发布，未列出可运行代码或数据与权重下载入口；独立复现仍需等待材料公开。

## 与其他工作对比

| 工作 | 柔顺来源 | 与 C-GMT 的差异 |
|------|----------|-----------------|
| [GMT](./paper-gmt.md) | 无显式柔顺；以统一策略刚性跟踪参考 | C-GMT 正是要解决这类通用跟踪器「抵抗外力」的问题；它冻结跟踪器，只在参考端加残差 |
| [OCLO](./paper-oclo-online-posture-compliant-loco-manipulation.md) | 力反馈驱动的参考偏移 | 同样修改参考而非策略；OCLO 从双末端目标在线生成姿态、不依赖人体动作数据，C-GMT 面向任意人体动作跟踪，并用学生从本体感知历史推断外力，无需力传感 |

关键取舍：改参考比重训跟踪策略便宜，也保留了预训练跟踪器的泛化；代价是柔顺能力受限于学生从本体感知推断接触的准确度。

## 结论

C-GMT 提供了把柔顺性加入通用动作跟踪器的模块化思路。

- 关注残差修正的参考是否保持动作可行，以及外力作用下的跟踪误差。
- 比较期望刚度与实际响应，不能只看无接触时的跟踪精度。
- 真机部署应结合接触场景验证安全性与鲁棒性；项目演示不能替代具体任务评测。

## 源码运行时序图

不适用：项目页目前仅标注代码待发布。

## 工程实践

同一参考轨迹下分别记录未扰动跟踪和受扰后的任务可完成性。

### 原文核对：证据与适用边界

Table II 测无外力的 LAFAN1 行走和动态动作，Table III 的 VLA 任务另施加外扰，两个结果不能互相替代。

残差使参考更柔顺并不等同力矩或接触安全认证，不外推到未经验证的机器人。

## 关联页面

- [GMT：通用全身动作跟踪](./paper-gmt.md)
- [OCLO：在线姿态与柔顺移动操作](./paper-oclo-online-posture-compliant-loco-manipulation.md)
- [全身控制](../concepts/whole-body-control.md)
- [Whole-Body Motion Tracking · 人形全身动作跟踪](../methods/whole-body-motion-tracking.md)：C-GMT 在冻结的通用全身运动跟踪器前叠加参考残差适配器，保留多动作跟踪能力的同时引入外力柔顺响应。
- [Teacher-Student 与 DAgger 训练](../methods/teacher-student-dagger-training.md)：论文先用真实接触力与柔顺 IK 构造特权教师动作，再蒸馏为仅依赖本体感知历史的学生适配器以支持真机部署。

## 参考来源

- [固定版原文核对](../../sources/papers/last500-inbound-health-20261212-192.md)

- [论文资料归档](../../sources/papers/compliant_gmt_arxiv_2610_22119.md)
- [项目页归档](../../sources/sites/compliant-gmt.md)
- [arXiv PDF](https://arxiv.org/pdf/2610.22119)：已通读方法部分（实验与附录以略读为准）：§I–§III（含 III-A 至 III-D）、§IV 开头三小节

## 推荐继续阅读

- [论文原文](https://arxiv.org/abs/2610.22119)
- [项目演示](https://venki1899.github.io/c-gmt/)
