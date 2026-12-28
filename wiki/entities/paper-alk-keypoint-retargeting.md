---
type: entity
project_id: alk-keypoint-retargeting
arxiv: "2612.41192"
code: https://github.com/ThoughtToTorque/alk-retarget-anon
repository_owner: ThoughtToTorque
tags: [paper, bit, nus, manipulation, contact-rich, motion-retargeting, vision-language-model, point-cloud-registration, admittance-control]
status: complete
updated: 2026-12-28
summary: "ALK 将单次接触丰富操作示范重放拆成 VLM 离散端点选择、闭式刚体对齐、有界配准与柔顺执行。"
original: ../../sources/papers/alk_retarget_arxiv_2612_41192.md
sources:
  - ../../sources/papers/alk_retarget_arxiv_2612_41192.md
  - ../../sources/repos/alk-retarget-anon.md
related:
  - ../concepts/contact-rich-manipulation.md
  - ../methods/admittance-control.md
  - ../tasks/manipulation.md
  - ./paper-aff-2409-01652-rekep-spatio-temporal-reasoning-of-relational-keypoint-c.md
---

# One-shot contact-rich manipulation via keypoint-anchored retargeting（ALK Retarget）

[arXiv:2612.41192v1](https://arxiv.org/abs/2612.41192v1) · [PDF](https://arxiv.org/pdf/2612.41192v1) · [仿真源码](https://github.com/ThoughtToTorque/alk-retarget-anon)

## 一句话定义

只用一条带 RGB-D 的机器人示范，通过视语模型选择任务轴两端的离散候选，再由几何求连续 6DoF 刚体变换，重放接触关键轨迹并以导纳吸收残差，无需为新场景训练策略。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| ALK | Axis-Lateral Keypoint | 任务轴端点及两侧点云质心 |
| VLM | Vision-Language Model | 视觉语言模型，回答离散选择题 |
| RGB-D | Red, Green, Blue and Depth | 彩色与深度观测 |
| TCP | Tool Center Point | 末端工具中心点 |
| ICP | Iterative Closest Point | 迭代最近点配准 |
| SVD | Singular Value Decomposition | 奇异值分解 |
| F/T | Force/Torque | 力与力矩测量 |

## 核心信息

| 项目 | 内容 |
|---|---|
| 机构 | 北京理工大学；新加坡国立大学 |
| 作者 | Xinjian Deng、Jianhua Liu、Haozhe Wang、Huishi Huang、Hao Gong、Marcelo H. Ang Jr. |
| 论文 | arXiv:2612.41192v1，2026-12-24 |
| 开放 | MIT 仿真 benchmark 源码；真机仅控制参数文档，完整评测记录待发布 |
| 平台 | robosuite 1.4.1 / MuJoCo 3.2.3；真实 UR3 + RG2 + RealSense L515 + 腕部六轴 F/T |

## 为什么重要

小批量产线的工装与物体姿态常变化，而操作技能本身不变。直接训练新策略耗费数据，纯 ICP 会在近对称物体上找到错误语义方向，连续坐标预测又容易有毫米至厘米偏差。ALK 把可计数的语义错误与确定性的连续几何计算分开，工程师可先检查感知对应与姿态病态性，再决定是否执行。适用范围是有可识别任务轴、相似实例、单物体的一次示范迁移，不能外推到任意多物体关系或跨类技能。

## 核心原理

1. 示范记录 approach / pre-grasp / post-action 三个 TCP 位姿关键帧。真实图像通过 GroundingDINO + SAM（必要时从 SAM proposals 选择 mask）取得有效深度点，2D k-means（k=8）后对每簇反投影点做3D均值。
2. VLM 在标号候选上选轴端点 φ1/φ2、抓取粗细区域 φ4/φ5，而非输出连续变换。单张目标图不能判断与示范的侧向交换关系，实验固定 φ3=0；掩码 proposal fallback 仍可能受 VLM 影响。
3. 沿两个被选的2D聚类中心划线，把深度掩码分成两半，分别取3D质心得 c3/c4。与 c1/c2 形成4点 ALK。Kabsch/SVD 最小化对应点距离平方并使 det(R)=+1，获得 T_init；真实硬件在对齐中仅用 c1,c3,c4（c2 仍用于划线）。
4. 用密集点云的对称平均最近邻距离做局部 Chamfer refinement。固定搜索每轴旋转±15°、平移±20 mm，步进5°/10 mm、两轮逐坐标下降；这是每轴 box 不是总量球界。最多各2000点，不保证全局最优。语义错选会换 basin，不能期望局部配准将180°错分支救回。
5. 对示范 ALK 中心化后的奇异值比 r=(σ2+σ3)/σ1<0.40，仿真扩张任务轴转动搜索为±90°（15°步进）再局部精修；其它轴保留基础局部搜索，推荐不使用 lateral depth prior。r 是条件性指标不是误差置信界，阈值来自同一组5种物体。三点非共线可辨识刚体位姿，第四点改善条件性；正轴/离轴间距与对称群 G 是不同问题，连续轴对称不能靠离散枚举恢复绝对方位。
6. 以 T_map 左乘演示 TCP 位姿。可选抓点平移修正，随后执行位姿序列。真实 UR3 用125 Hz 导纳：质量—阻尼响应 M·v̇+D·v=F_ext 加跟踪 twist；导纳无独立刚度项，每 waypoint 重新读机器人位姿锚定。仿真为 OSC 而非该导纳回路。

## 流程总览

```mermaid
flowchart TD
  A["一次 RGB-D 示范及 TCP 关键帧"] --> C["物体 mask 与有效深度点"]
  B["新场景 RGB-D"] --> C
  C --> D["二维聚类与三维候选质心"]
  D --> E["VLM 或仿真 oracle：端点索引"]
  D --> F["按轴分割点云两侧"]
  E --> F
  F --> G["有序 ALK 对与条件性"]
  G --> H["Kabsch 闭式刚体对齐"]
  C --> I["有界 Chamfer 配准"]
  H --> I
  G --> I
  I --> J["TCP 位姿重定向与可选抓点修正"]
  A --> J
  J --> K["仿真 OSC 或真机导纳执行"]
  K --> L["任务成功与分阶段失败计数"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant Q as demo/quickstart.py
  participant R as pipeline/retarget_runner.py
  participant S as simtasks/scene_pairs.py
  participant U as pipeline/perception.py
  participant O as pipeline/oracle.py
  participant A as alkbench geometry
  participant X as simtasks/motion.py
  Q->>R: run_pair(task, seed)
  R->>S: ensure_pair, ensure_demo
  S-->>R: RGB-D, masks, TCP waypoints
  R->>U: perceive both scenes
  U-->>R: CandidateSet
  R->>O: solve oracle choices
  O-->>R: ordered ALK and grasp regions
  R->>A: procrustes, bounded_registration
  A-->>R: T_map
  R->>A: retarget waypoints
  A-->>R: mapped TCP trajectory
  R->>X: execute_waypoints
  X-->>R: execution diagnostics
  R->>R: success_checker and save rollout JSON
```

这是公开 quickstart 的 oracle 仿真实际入口，不是 VLM 或真机控制时序。真实模型试验的额外路径为 campaign 驱动与 `VLMSolver.solve`，需要单独部署模型。详见[源码归档](../../sources/repos/alk-retarget-anon.md)。

## 实验结果与比较

| 试验 | 作者报告 | 条件与边界 |
|---|---:|---|
| 主仿真 ours_full | 243/300 = 81.0% | 5任务×60 seed，oracle 离散答案和 GT mask；ICP 160/300 |
| Qwen 同模型对照 | ours 205/300；MOKA 136/300；ReKep 69/300 | 同场景、同 OSC；均一次重定向，不完整复现 ReKep 连续跟踪及路径约束 |
| Gemma-3-27B-IT | ours 120/300；MOKA 115/300；ReKep 75/300 | 提示不变；ours vs MOKA p=0.66，无显著领先 |
| 仿真细长 pour，自适应 | 33/60→57/60 | oracle；其余240 seed 未触发；Qwen 实际离散回答时仅205→206/300 |
| 真机 UR3 | 34/50（68%） | GPT-5.2，固定配准、3点对齐、导纳；rim/pour/carton/cap/bolt 分别8/7/7/6/6，每项10次 |
| 真机消融及 ICP | 无配准23/50，无柔顺31/50，Mask+ICP 20/50 | ICP 纯位置跟踪，完整法导纳；差异混有控制影响，样本不足作显著性判断 |

真实模型不同与仿真/硬件任务接触动力学不同，两个68%不可视为同一部署效果。仿真 pour 是方块方向倾斜而非液体；cap 的成功判据仅看绝对 yaw 变化；螺母拔除与真机螺纹旋出不同。oracle 对应 Procrustes 263/300、FPS-4 255/300高于完整法，代表完美对应条件上界而非可部署系统。

真机16次失败：错离散语义5、几何残差8、接触阶段3；两扭转任务接触 engagement 17/20，不等于扭转最终成功。瓶子→螺栓跨类仅3/10。单图 C2 对称 pour 容易180°翻转；对称对象按 mod-G 评价时，ICP 可辨识转动分量更准确。模型选择建议实测每任务约60离线查询，比较无序端点对正确率与最强恒定答案（Qwen 36%、Gemma 12%、恒定9%），然后才安排闭环实验。

## 结论

该方法更适合作为少样本、精细接触任务的几何/控制流水线，而不是通用机器人策略或已证明任意模型有效的 VLM 接口。

- 先验证同类物体任务轴、掩码、手眼标定与实际接触点，不只检查 Chamfer。
- 对不同 VLM 分别估计端点选择准确率；模型换代不能直接继承 Qwen 结果。
- 优先比较固定与自适应配准，明确后者目前仅有仿真证据，警惕阈值同任务拟合。
- 分开评价语义分支、几何误差、真实接触与整任务成功；不以仿真 OSC 结果声称导纳有效。
- 复现以 oracle 仿真几何单测起步，真机需独立的安全验证、标定与驱动集成。

## 工程实践

- 公开 repo 固定提交 `c1d37506038ed914f5588e1865b3c02f5762e8ac`，README 有 `demo/quickstart.py`、`demo/mini_benchmark.py` 和对应 campaign/table generator；默认 oracle 仿真无需本地 VLM，真实 VLM 实验需额外权重/endpoint。
- 实跑公开仓库 CPU 单测子集112通过、1跳过（live VLM）；另排除因缺 imageio 导入失败的仿真相关测试文件 `test_pour_criterion.py`，未复跑仿真 rollout。
- 原始评测 records 待接受后发布，无直接下载完整数据。固定版本与场景 seed 可重生成仿真输入；源码仓库明确不含实际 UR3 驱动，参数文档不能替代真机部署程序。
- 留意 `run_pair(adaptive=True)` 同时开启 auto depth prior；论文推荐 selective widening 不加 prior，应按 `pipeline/campaign_g.py` 对应设定复现。
- 硬件准入要检查对向接触、腕力/力矩、关节可达性与限位；125 Hz 是真机控制循环，并非 VLM 调用频率。

## 局限与风险

- 观测到的单个视角质心依赖可见表面，即使提高像素仍会偏置；遮挡和金属高反光会引起 mask/depth 误差。
- 单次刚体映射不是多尺度/新类别通用变形模型。连续对称、不明显任务轴、非刚性或多个交互物体的场景不满足前提。
- 自适应阈值与离轴1.5cm经验门槛均由测评对象本身确定；未有新对象及硬件独立阈值验证。
- 未独立复跑全量实验和真机，论文数值为作者报告。公开评测源码和少量测试通过不代表真实机器人部署认证。

## 关联页面

- [接触丰富操作](../concepts/contact-rich-manipulation.md)
- [导纳控制](../methods/admittance-control.md)
- [机器人操作任务](../tasks/manipulation.md) — ALK 的一次示范几何迁移与接触执行属于操作任务的子问题。
- [ReKep（关系关键点约束）](paper-aff-2409-01652-rekep-spatio-temporal-reasoning-of-relational-keypoint-c.md)
- [接触丰富操作纵深路线](../../roadmap/depth-contact-manipulation.md)

## 参考来源

- [论文全文归档](../../sources/papers/alk_retarget_arxiv_2612_41192.md)
- [官方公开源码与运行核查](../../sources/repos/alk-retarget-anon.md)

## 推荐继续阅读

- [原论文 PDF v1](https://arxiv.org/pdf/2612.41192v1)
- [ALK 源码及复现实验入口](https://github.com/ThoughtToTorque/alk-retarget-anon)
