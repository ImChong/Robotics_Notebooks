---
type: entity
project_id: inspatio-r2s2r
arxiv: "2612.21930"
project: https://r2s2r.inspatio.com/
code: https://github.com/inspatio/InSpatio-R2S2R
repository_owner: inspatio
tags: [repo, sim2real, manipulation, imitation-learning, dataset]
status: complete
updated: 2026-12-16
related:
  - ../methods/sim2real-transfer-workflow.md
  - ../methods/robot-learning-data-pipelines.md
  - ../tasks/manipulation.md
sources:
  - ../../sources/sites/inspatio-r2s2r-report.md
  - ../../sources/repos/inspatio-r2s2r.md
original:
  - ../../sources/sites/inspatio-r2s2r-report.md
summary: "InSpatio-R2S2R 把经标定的双臂工位重建成仿真任务，比较仿真示范训练与仿真中开发的代码控制器在同一真机工位上的表现。"
---

# InSpatio-R2S2R: An Open-Source Real-to-Sim-to-Real System for Learning Robot Manipulation from Simulation · 从真实工位到仿真学习再回真机

## 一句话定义

先重建和标定真实工位，再用仿真生成示范或验证控制程序，最后把策略部署到同一双臂 AgileX PiPER 工位。主实验不使用目标任务的真机示范，但仍依赖真实工位测量与校准。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
| --- | --- | --- |
| R2S2R | Real-to-Sim-to-Real | 从真实工位重建，经仿真开发再回真机 |
| DR | Domain Randomization | 随机改变仿真物理或外观 |
| OOD | Out of Distribution | 环境条件或对象超出训练分布 |
| CaP | Code-as-Policy | 用明确的控制程序执行任务 |

## 为什么重要

仿真规模大不等于真机成功。报告在同一工位分别量化外观与物理随机化、专家轨迹质量和部署时序，让人能区分是「数据没覆盖」还是「控制执行没对上」。

## 核心机制

1. 用标定数据求双臂基座与相机外参，也提供从工位照片重建的替代流程。物体资产检查碰撞、下落稳定性和夹持；发布库由专有 Topos 生成，公开的照片转资产流程不是 Topos 本身。
2. 有真值的仿真专家在 Isaac Sim 中生成 22 种物体的 4,400 条示范。重渲染时可以固定动作和标签、改变材质或光照；Rich DR 包含 30% 标定外观、70% 随机化外观。数据契约为 LeRobot v2.1，20 Hz、三路相机和 14 维关节及夹爪位置。
3. 同一批示范用于微调 π0.5 与从头训练 INTACT；另一条路线在 MuJoCo 中试验代码控制器，不靠示范训练。部署时应区分控制发布频率与推理频率；报告附录 C.3 的 20 Hz 设置下，π0.5 可后台接续动作块，INTACT 使用串行执行。

```mermaid
flowchart LR
    A["工位标定与物体照片"] --> B["仿真几何、相机与接触检查"]
    B --> C["专家轨迹与外观重渲染"]
    B --> D["MuJoCo 代码控制器评测"]
    C --> E["微调 π0.5 或训练 INTACT"]
    E --> F["受监督的双臂 PiPER 真机验证"]
    D --> F
```

## 工程实践

报告表 3 的真机任务以目标物进篮为成功；以下分子来自官方 README，分母来自报告附录 D：

| 策略 | 同分布 | 灯光变化 | 留出物体 |
| --- | --- | --- | --- |
| π0.5 | 81/88（92.0%） | 39/44（88.6%） | 32/40（80.0%） |
| INTACT | 71/88（80.7%） | 19/44（43.2%） | 20/40（50.0%） |
| CaP | 72/88（81.8%） | 26/44（59.1%） | 21/40（52.5%） |

- 表 5 在同样 4,400 条轨迹及 22 个物体下，给改良专家加入物理和外观随机化，真机灯光变化从 40.9% 到 88.6%。在完整随机化下改良专家，留出物体从 47.5% 到 80.0%。两组对照不要混为同一单因素实验。
- 表 4 另比较 6 种物体的 180 条真机遥操作与 1,200 条仿真轨迹。约 4 操作员小时和约 45 分钟（8 张 RTX PRO 5000 的墙钟时间）不是同一种成本口径；不把 12.0 秒与 19.5 秒当成所有回合的节拍。
- **先做桌面评测。** 官方 quickstart 的 MuJoCo 示例不等于论文三种策略真机试验。按固定提交静态核对：入口 `cli/__main__.py` 分发到 `cli/policy.py`，再由 `code_policy/commands.py` 把任务目录、策略和划分交给 `evaluate.py` 判定。

```mermaid
sequenceDiagram
    participant U as r2s2r code-policy eval
    participant E as evaluate_policy
    participant B as MuJoCo 任务后端
    participant P as 控制程序
    U->>E: 传入任务目录、策略、划分与种子筛选
    E->>B: 选择工况并按种子复位
    E->>P: reset 任务上下文
    loop 未终止且未达到步数上限
        E->>P: act 读取观测
        P-->>E: 返回动作
        E->>B: step 执行动作并取回观测
    end
    E->>B: grade 按任务结果打分
    E-->>U: 汇总 scorecard 与门槛检查结果
```

**数据与重定向就绪度：** 当前是 USD 物体资产，能作为新工位仿真的输入，不是可直接重定向到其他机械臂的动作轨迹；更换机体仍需重新验证相机、关节、夹爪与接触。

## 局限

只有一个双臂工位的单物体桌面抓放；仿真留出 10 种物体，真机留出 20 种，不能直接用两个百分比算同一对象集的迁移损失。接触刚度、摩擦等仍依赖先验或随机化，真机保护与分阶段放行不能假定由软件强制保证。开放代码为 Apache-2.0；公开资产 1,218 件，资产许可卡列 CC BY 4.0。当前数据版本未发布 LeRobot 轨迹，INTACT 接入代码也仍列为待发布。此次未运行代码、下载资产或上真机。

## 关联页面

- [Sim2Real 迁移工作流](../methods/sim2real-transfer-workflow.md)：先保证标定与动作时序，再按独立条件验收。
- [机器人学习数据管线](../methods/robot-learning-data-pipelines.md)：分清资产、示范轨迹和策略权重。
- [机器人操作](../tasks/manipulation.md)：此处的成功条件是入篮，不可外推到复杂接触工艺。

## 参考来源

- [arXiv:2612.21930v1 全文](https://arxiv.org/html/2612.21930v1)：复核表 3 的三个真机划分与附录 D 的对象范围；此为既有技术报告的公开论文入口，不另建实体。

- [项目页](https://r2s2r.inspatio.com/) · [作者报告](https://github.com/inspatio/InSpatio-R2S2R/blob/4a076bbc238db27791240d719d78ae33aec5048a/docs/InSpatio-R2S2R.pdf) · [官方源码](https://github.com/inspatio/InSpatio-R2S2R/tree/4a076bbc238db27791240d719d78ae33aec5048a)
- [Hugging Face](https://huggingface.co/datasets/inspatio/R2S2R) · [ModelScope](https://www.modelscope.cn/datasets/InSpatio/R2S2R)

## 推荐继续阅读

先读技术报告 §3、表 3 和表 5，再读附录 C.3 和 D，核对实际的执行时钟、对象划分与分母。想试评测，先看桌面 quickstart 和官方的工位保护限制。
