---
type: entity
project_id: softskill
arxiv: "2612.47051"
project: https://opendrivelab.com/SoftSkill
code: https://github.com/OpenDriveLab/SoftSkill
dataset: https://huggingface.co/datasets/OpenDriveLab-org/SoftSkill_dataset
tags: [paper, soft-robotics, dexterous-manipulation, vla, reinforcement-learning, sjtu, hku, fudan, shanghai-innovation-institute]
status: complete
updated: 2026-12-31
summary: "五指柔性气动手将11个执行变量压为离散原语，冻结π0.5与阶段预测，仅在关键接触阶段用真机RL优化；明确区分已适配环境与未见物体。"
original: ../../sources/papers/softskill_arxiv_2612_47051.md
sources:
  - ../../sources/papers/softskill_arxiv_2612_47051.md
  - ../../sources/repos/softskill.md
  - ../../sources/sites/softskill.md
related:
  - ../methods/hierarchical-reinforcement-learning.md
  - ../methods/imitation-learning.md
---
# SoftSkill：柔性手原语与分阶段真机在线强化学习

## 一句话定义

将五指软手的被动顺应、预定义多指动作原语与冻结 VLA 上的阶段特定在线 RL 组合，在关键接触阶段优化，而不是逐个控制手指或更新整套模型。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| UMI | Universal Manipulation Interface | 手持示教接口 |
| VLA | Vision-Language-Action | 视觉语言动作模型 |
| SFT | Supervised Fine-Tuning | 示教监督微调 |
| RL | Reinforcement Learning | 真实交互奖励学习 |
| TD | Temporal Difference | 阶段内部时序差分更新 |
| IK | Inverse Kinematics | 逆运动学 |

## 为什么重要

手形顺应和原语预设分担了精密接触控制的探索负担。柔软结构适配小几何偏差，策略着重选择原语与手臂运动；关键阶段独立优化可降低长程稀疏奖励与梯度干扰。

## 核心信息

| 项目 | 内容 |
|---|---|
| 论文 | arXiv:2612.47051v1（2026-12-29） |
| 作者 | Longyan Wu、Jieji Ren 等 |
| 机构 | 上海交通大学、上海创智学院（Shanghai Innovation Institute）、香港大学、复旦大学 |
| 硬件 | PiPER 六轴、五指手（9 气动＋2 拇指旋转），双 RGB 640×480@30fps |
| 开放状态 | Apache-2.0 官方训练/推理/采集代码，CC BY 4.0 示教集；项目页403，完整策略检查点未确认 |

## 核心原理与流程总览

1. SoftUMI 用 VR 位姿及按钮选择原语，30Hz 记录双 RGB 和动作，离线 IK 得6关节状态；低层用固定泵阀时序和两拇指角度执行动作，不重复触发同一原语。
2. 针对任务 SFT π0.5，输出手臂相对关节偏移及动作原语编号。冻结模型，8 层双向 Transformer 以 query 压缩为 2048 维 RL token；离线 8 层 decoder 重建图像特征（20% 前序 token 丢弃），部署弃用 decoder。
3. 因果 history token 和机器人状态预测 2K+1 相位，连续一致才按序前进。关键阶段启用已 ready 的局部 actor，其他阶段使用 VLA；改变 prompt 会重新推理。
4. 独立阶段 actor/双 critic/target/replay，成功末步 +1、其他 0；阶段终止不跨阶段 bootstrap。参考监督、人工干预监督与残差平滑约束，在线只更新轻量模块。共享冻结 VLA，不需额外 VLA forward 提取 token（阶段切换重算例外）。

```mermaid
flowchart TD
  A["SoftUMI 30Hz 示教"] --> B["离线 IK / 任务 SFT π0.5"]
  B --> C["冻结 VLA 参考动作"]
  B --> D["冻结 2048 维 RL-token encoder"]
  D --> E["历史状态 + 阶段预测"]
  C --> F["非关键阶段：参考动作"]
  C --> G["关键阶段：残差 actor"]
  E --> F
  E --> G
  F --> H["关节限位与离散原语 / 柔性手"]
  G --> H
  H --> I["执行轨迹 + 人工阶段结果"]
  I --> J["阶段独立 replay / twin critics"]
  J --> G
```

## 源码运行时序图

```mermaid
sequenceDiagram
  participant R as rl/robot.py
  participant S as rl/server.py
  participant E as rl/session.py Episode
  participant F as rl/policy.py Frozen
  participant L as rl/learner.py Online
  R->>S: WebSocket query obs
  S->>E: request / query
  E->>F: encode / phase
  F-->>E: z, state, reference, phase
  E->>E: Progress + ready actor + residual
  E-->>R: absolute 16x7 actions
  R->>R: 10/30Hz chunk消费、200Hz关节发布目标
  R->>R: 原语、限速、新鲜度检查
  R->>E: end / row / label
  E->>L: submit stage clip
  L->>L: 独立 replay / learner
```

固定源码 9d296ef9。服务器一次只接受一个 robot session；clip label 必须在结束后提交，不能驱动阶段前进。频率是代码目标非测量延迟。真实机器人启动会 home，未在本次核查执行。

## 实验评测与对比

| 条件（作者真机） | π0.5 SFT | SoftSkill 在线适配 |
|---|---:|---:|
| 原环境抓取 | 25/30 | 30/30 |
| 翻书含书签 | 24/30 | 30/30 |
| 四阶段淘洗 | 16/30 | 28/30 |
| 六新环境（每个单独适配） | 77/180 | 180/180 |
| 人工移动橙子 | 0/30 | 28/30 |

- 100 示范逐变量0/30、原语13/30；360示范逐变量13/30、原语26/30，匹配43.3%时原语示范少72.2%。10人试验总示教时间下降77.2%，排除一次性准备与标定后下降36.2%。
- Table S6：抓取100示范15.03分，23交互clips适配2.72分、键盘主动1.81分；六环境平均17.3 clips；不是全模型零样本环境迁移。
- Table S7：原环境15未见物15/15，已适配六环境23种未见物90/90，29未见书签29/29、4未见食材4/4。握手、生日为 VLA 定性演示。
- 双腔指和拇指力在300 kPa分别9.24N与4.8N；整手包络举起5.5kg，不能当作每指额定负载或人体接触安全认证。

## 工程实践与局限

- 开放数据卡749示范、1498视频、338248轨迹行；API 文件列表核对5任务CSV计数相符，未下载全量。代码含任务 profile、JAX GPU、ROS2 Humble 等路径；部分第三方二进制不等于源码开放，推理权重仍待确认。
- 论文原语表与发布配置因更换手部后重标定而不同；检查接触硬件与动作范围。README 明确 IK 失败帧可能复用上一解或零；检查失败率再训练。
- 连续手内旋转/调整仍需要新原语；人工 reset、人工阶段结果标签与干预是实际学习流程，不能据少量在线 clips 宣称无人值守。
- 本次论文全文含补充材料核读；13 个 Python 源 AST 与7项 Progress 源码断言通过；未跑 GPU、真机或完整控制链。

## 结论

机械顺应与低维原语可以将长程灵巧任务分解为关键接触阶段的真机学习，但效果受硬件、阶段划分和干预协议约束。

- 先验证原语覆盖范围、失败及重复触发，再谈泛化。
- 环境适配与未见物体测试分别统计。
- 冻结 VLA、token 与阶段分类器，检查在线训练的局部归因。
- 区分仿真或静态验证、真实闭环与人身安全；报告维护成本和人工 reset/label。

## 关联页面

- [分层强化学习](../methods/hierarchical-reinforcement-learning.md)
- [模仿学习](../methods/imitation-learning.md)
- [接触操作纵深](../../roadmap/depth-contact-manipulation.md)

## 参考来源

- [论文正文及补充材料核读归档](../../sources/papers/softskill_arxiv_2612_47051.md)
- [官方源码核对](../../sources/repos/softskill.md)
- [项目页核查与数据](../../sources/sites/softskill.md)

## 推荐继续阅读

- [arXiv HTML](https://arxiv.org/html/2612.47051v1)
- [数据卡](https://huggingface.co/datasets/OpenDriveLab-org/SoftSkill_dataset)
