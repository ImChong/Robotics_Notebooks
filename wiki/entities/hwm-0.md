---
type: entity
project_id: horizon-hwm-0
tags: [horizon-robotics, world-action-models, wam, manipulation, joint-modeling, egocentric-video, flow-matching]
status: complete
updated: 2026-12-12
project: https://horizonrobotics.github.io/HWM/
code: https://github.com/HorizonRobotics/HWM
weights: https://huggingface.co/collections/HorizonRobotics/hwm
summary: "地平线 HWM-0 用视觉语言条件连接视频与动作专家，先在混合视频上学习世界预测，再联合训练视频与动作。官方技术报告区分仿真成功率、DROID 真机进展与完整任务成功率。"
original:
  - ../../sources/papers/hwm-0-technical-report.md
sources:
  - ../../sources/papers/hwm-0-technical-report.md
  - ../../sources/sites/hwm-0-horizon-robotics.md
  - ../../sources/repos/horizonrobotics-hwm.md
  - ../../sources/models/hwm-0-preview-robodojo.md
related:
  - ../methods/vla.md
  - ../tasks/manipulation.md
  - ../concepts/world-action-models.md
  - ./robodojo.md
  - ./xpolicylab.md
  - ../../roadmap/depth-wam.md
---

# HWM-0：统一世界建模扩展机器人学习 / Scaling Robot Learning through Unified World Modeling

## 一句话定义

HWM-0 是地平线世界模型团队的机器人操作模型，共用视觉语言理解，在潜空间预测未来，再让动作专家读取预测特征生成机器人动作。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| WAM | World-Action Model | 联合学习未来观测与机器人动作 |
| VLM | Vision-Language Model | 向两个专家提供场景和任务条件 |
| DiT | Diffusion Transformer | 此处的视频与动作 Transformer 专家，通过流匹配训练 |
| KV | Key–Value | 动作注意力读取的视频键和值 |
| PS / SR | Progress Score / Success Rate | 分别衡量任务完成进度与完整成功 |

## 为什么重要

公开视频能提供大量物理变化，但通常缺失机器人控制标签。HWM-0 先让视频分支只学未来，再利用可得的运动与机器人指令对齐动作分支。其设计值得和两类模型对照：它既不先解码整段 RGB 再估计动作，也不只是训练时加一个未来预测损失，公开结构显示动作专家直接读取视频预测特征。

## 核心原理

1. **理解先学。** 第一个阶段监督微调理解分支，覆盖具身识别、空间定位、子任务和进度预测。
2. **视频先训练。** 在混合人、机、仿真视频上用流匹配建模未来；视频专家不读动作 token，因此该阶段不需要机器人动作标签。报告表 1 记载人类第一视角视频 **98,904.64 小时**、真机 **7,029.42 小时**、仿真 **2,221.34 小时**，共 **108,155.40 小时**、约 568 万回合。它们是语料的唯一计量，不是训练采样权重、运行时长或已开放数据集。
3. **视频与动作联合训练。** 冻结的 VLM 对两个专家提供条件。动作专家的查询在选定层读取当前与加噪未来的视觉 K/V；视频专家不读取动作 token。视频分支不必先把潜变量解码成可观看的 RGB，动作分支就能使用其特征。公开架构图还区分视频内部的时空位置编码与视频–动作注意力的时间对齐，不代表两个分支以相同频率采样。共享动作将人和机器人统一到手腕原点，用当前观测帧的相机坐标表示整段末端轨迹；机器人原生控制由独立输入投影和输出头保留。

```mermaid
flowchart LR
    obs["当前图像"] --> vlm["VLM：场景与指令语义"]
    cmd["任务指令"] --> vlm
    obs --> vid["Video DiT：预测未来潜表示"]
    hist["压缩的历史帧"] --> vid
    vlm --> vid
    vlm --> act["Action DiT：生成动作块"]
    state["机器人状态与本体动作表示"] --> act
    vid -->|"选定层的视觉 K/V，单向读取"| act
    act --> ctrl["机器人动作"]
    vid -.-> rgb["可选：可视化未来视频"]
```

## 源码运行时序图

固定到官方 RoboCasa365 评测提交 [`ed2e126c`](https://github.com/HorizonRobotics/HWM/tree/ed2e126c0a2e99ae3f5c680e3ecf5c54144cf122)，这是公开的仿真评测路径，不是 DROID 真机或衣物演示的控制代码；未运行。

```mermaid
sequenceDiagram
    participant Launch as run.sh
    participant Eval as evaluation.runner
    participant Server as policy.serve
    participant Model as HWM-0 policy
    participant Sim as RoboCasa365
    Launch->>Eval: 启动评测进程
    Eval->>Eval: local_servers 准备校验权重
    Eval->>Server: 每张选用 GPU 启动本地策略服务
    Eval->>Server: GET /ready
    Eval->>Sim: 用任务和 seed 初始化回合
    loop 闭环重新规划
        Sim-->>Eval: 相机、状态与任务指令
        Eval->>Server: POST /action，含观察历史与独立模型种子
        Server->>Model: 合批 model.predict
        Model-->>Eval: 经服务返回 48 × 11 动作块
        Eval->>Sim: 重采样并最多执行 16 步 env.step
    end
    Eval->>Eval: 写入 episodes.jsonl 和 summary.json
```

## 工程实践

| 场景 | 报告结果 | 请勿混用 |
|---|---|---|
| RoboTwin 2.0（表 6） | Clean **93.08%**、Random **89.62%**，均值 **91.35%** | 均值在该表领先，Clean 并未拿第一；同一检查点用 Clean 示范训练 |
| LIBERO-Plus（图 5 / 表 8） | 图 5 与表 8 的 Reported 列为 **94.2%**；七类扰动等权重算 **94.5%** | 该等权指标低于 Motubrain 2.0 的 **95.4%**，不能据图概括所有基准全面第一 |
| RoboDojo Sim（表 2） | 五类任务平均 SR **40.89%** | 不等于同数值的 RoboCasa 原子任务扩展曲线，也不能自动归给旧 Preview 权重 |
| DROID 八项真机通用操作（§4.4.1） | **进展 75.75%，完整成功 35.0%（28/80）** | 每任务同样十个初始布局；GR00T 1.7 完整成功 37.5%，HWM-0 在 30 个组合回合中仅完成 4 个 |
| Wuji 双臂灵巧操作（表 16） | 三项 **39/60**；其中挂衣 **17/20**，灯泡安装 **6/20** | 每项另外用 3–6 小时遥操作数据适配；不是只看人类视频后零样本真机挂衣 |

复现优先选**源码和权重成对发布**的配置：[RoboCasa365](https://github.com/HorizonRobotics/HWM/tree/ed2e126c0a2e99ae3f5c680e3ecf5c54144cf122) 独立于 [Mind2Act World](https://github.com/HorizonRobotics/HWM/tree/779b9229d3c3506a164f720849d7a1f3c3cca3aa)。前者模拟器客户端每轮检查 `48 × 11`，重采样后至多执行 16 步；后者文档明确 ARX X5 的三路 RGB、joint14 和 48 步预测 / 30 步执行。不能跨配置复用动作归一化、权重或硬件需求。旧 [RoboDojo Preview](https://huggingface.co/HorizonRobotics/HWM-0-Preview-RoboDojo) 另有自身模型卡和适配器口径。

## 局限与风险

- 官方已发布 34 页技术报告预览及部分评测实现和检查点；API 仍标待发布。报告末注说更完整的实现细节、评测协议与补充实验留待后续版本。不能把公开评测分支当完整的预训练代码、语料或 DROID 真机发布包。
- 方案利用多种数据，但独立机器人动作监督并未消失。开环动作 MSE、生成视频是否合理、闭环完成率应分开验证。
- 报告区分内置 VLM planner 的 HWM-E2E 与使用独立外部智能体的 HWM-Agent。后者在六项 RoboDojo 仿真任务上把直接执行 SR 从 13.67% 升至 48.37%，同时使用额外推理；两项真机演示不是仿真定量结果。
- HF 同集合还含 CogWAM、Ego4WAM，不能把它们的代码、权重或分数算到 HWM-0 名下。

## 结论

把 HWM-0 当作「语义条件、未来潜变量、动作专家分工」的 Joint WAM 案例；实际部署先检查同版代码与检查点，不以演示代替评测。

## 关联页面

- [VLA](../methods/vla.md)：比较将视觉语言条件直接映射到动作，与 HWM-0 让动作专家额外读取未来视觉特征的做法。
- [机器人操作](../tasks/manipulation.md)：对照通用操作与灵巧操作的任务边界，分开核对仿真与真机的成功率。
- [世界动作模型](../concepts/world-action-models.md)：对照视频计划后解码与联合世界–动作建模。
- [RoboDojo](./robodojo.md)：查看任务类别和仿真/真机边界。
- [XPolicyLab](./xpolicylab.md)：理解策略适配器、权重和客户端之间的契约。
- [世界动作模型纵深路线 Stage 3](../../roadmap/depth-wam.md#stage-3-joint-wam共享骨干下联合预测未来与动作)：比较联合预测中的信息流与训练目标。

## 参考来源

- [34 页官方技术报告预览及读后核对](../../sources/papers/hwm-0-technical-report.md)
- [HWM-0 官方项目页归档](../../sources/sites/hwm-0-horizon-robotics.md)
- [HorizonRobotics/HWM 仓库核对](../../sources/repos/horizonrobotics-hwm.md)
- [HWM-0-Preview-RoboDojo 模型卡与快照核对](../../sources/models/hwm-0-preview-robodojo.md)

## 推荐继续阅读

- [官方技术报告预览（固定提交 PDF）](https://github.com/HorizonRobotics/HWM/blob/1a7f3770a58c3701a25dd1177054421b55a381e2/assets/hwm-0-technical-report-preview.pdf)
- [HWM-0 官方架构与评测面板](https://horizonrobotics.github.io/HWM/#model)
- [RoboDojo Preview 模型卡](https://huggingface.co/HorizonRobotics/HWM-0-Preview-RoboDojo)：单独核对动作表示、观察输入和检查点范围。
