---
type: entity
project_id: sutar
arxiv: "2612.40558"
project: https://fccyin.github.io/sutar-project/
code: https://github.com/FCCYIN/SuTaR
weights: https://huggingface.co/FCCYIN/SuTaR-SmolVLA
status: complete
updated: 2026-12-27
tags: [paper, bit, vla, tactile, contact-rich, manipulation, flow-matching]
summary: "在流匹配 VLA 的四个中间层训练触觉残差，通过代理搜索、策略双 forward 验证与显式残差目标提高接触操作成功率；六项仿真 SuTaR-S 69%、SuTaR-G 72%，三项真机 GR00T 62.7%，只公开仿真 checkpoint。"
original:
  - ../../sources/papers/sutar-arxiv-2612-40558.md
sources:
  - ../../sources/papers/sutar-arxiv-2612-40558.md
  - ../../sources/sites/sutar-project.md
  - ../../sources/repos/sutar.md
related:
  - ../concepts/contact-rich-manipulation.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
  - ./paper-vitar.md
---

# SuTaR：代理引导的触觉残差学习

## 一句话定义

让当前流匹配 VLA 在训练时验证代理模型提出的隐藏特征触觉残差改进，并让适配器学习通过验证的完整残差，部署时保留触觉适配器、去掉候选搜索和代理。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| SuTaR | Surrogate-Guided Tactile Residual Learning | 代理引导触觉残差学习 |
| VLA | Vision-Language-Action | 视觉、语言到机器人动作 |
| TRA | Tactile Residual Adaptation | 同触觉架构、只用动作流监督的消融 |
| T3 | Transferable Tactile Transformers | 冻结触觉表征编码器 |
| FiLM | Feature-wise Linear Modulation | 逐特征仿射调制 |
| CF | Contact-related Failure | 作者人工判定的接触相关动作错误的失败试验 |

## 为什么重要

仅把触觉作为输入，不代表策略会在有阻碍时及时修正、在对齐后继续插入。SuTaR 将末端动作误差反解为经过验证的中层触觉特征改进，而不是直接学关节动作增量。对照 TRA 的同部署架构可以隔离训练目标这一变量，更适合评估监督设计是否有效。

| 项目 | 信息 |
|---|---|
| 原文 | [arXiv:2612.40558v1](https://arxiv.org/abs/2612.40558v1)，2026-12-24 UTC |
| 机构 | Shiyue Technology、北京理工大学（Beijing Institute of Technology） |
| 作者 | Bo Yin、Jingyun Chang、Yifan Chen、Kaiyou Song |
| 实现 | GR00T N1.7-3B 和 SmolVLA，冻结 T3 编码器；四个注入点 |
| 发布 | [项目演示](https://fccyin.github.io/sutar-project/)、[GitHub](https://github.com/FCCYIN/SuTaR)、[SmolVLA 权重](https://huggingface.co/FCCYIN/SuTaR-SmolVLA)、[GR00T 权重](https://huggingface.co/FCCYIN/SuTaR-GR00T)，仅仿真 checkpoint |

## 核心原理与流程总览

```mermaid
flowchart TD
    OBS["图像、语言、本体、动作示范"] --> N["相同噪声和流时间的 native forward"]
    T["每指触觉 RGB"] --> E["冻结 T3 编码器"]
    E --> N
    N --> CTX["缓存隐藏状态、残差、预测速度"]
    CTX --> SR["条件响应代理"]
    SR --> Q["联合低秩残差搜索"]
    Q --> V["modified forward 验证"]
    N --> V
    V --> S["所有有效响应训练代理"]
    V --> A{"实际流误差降低至少 20%"}
    A -->|接受| R["拟合候选状态的完整残差"]
    A -->|拒绝| X["无残差目标"]
    R --> F["动作流监督与适配器残差监督"]
    F --> INF["部署策略保留触觉适配器"]
```

- 四个注入点：SmolVLA blocks 5/7/9/11；GR00T 10/14/18/22（零基）。每层隐藏状态查询每指一个 T3 token，池化触觉控制 sigmoid gate，增加门控特征残差。动作速度读出不变。
- 低秩候选每位置 32 维，固定随机映射、原残差 RMS 缩放与半径 0.1 的约束；缓存上下文输入代理，12 步 Adam 搜索保留最优预测，20% 随机候选，5000 步 warm-up 且至少 64 代理更新后启用目标。
- modified forward 使用相同观测/噪声/流时间评估实际误差。有效候选均训练代理，只有真实 MSE 改善达到 20% 的才训练触觉残差；目标是候选状态上完整 residual，而非只拟合增量。L_policy = L_fm + 0.1 L_rt，残差梯度只进适配器，flow loss 仍更新已启用的策略参数。不能说整个 VLA 均冻结。
- 附录 A 在固定流时间下证明一步终点误差与速度误差成比例，代理误差会颠倒小幅改善，故增加真实 forward。候选残差完全匹配且其余参数固定时可恢复验证的响应；近似拟合充分条件的 10.6% 范数裕度只适用于该样本，不是闭环接触成功率保证。

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant CLI as scripts/train.py
    participant Native as backend trainer
    participant Aux as AuxController
    participant Solver as method/common/solve.py
    participant Server as deployment/server/smolvla.py
    participant Sim as UniVTAC Policy
    CLI->>Native: 本地数据和模型，生成 torch.distributed.run
    Native->>Aux: forward 捕获 adapter hooks 与 RNG
    Aux->>Solver: 带 mask 的候选坐标搜索
    Solver-->>Aux: 最佳候选
    Aux->>Native: trial 验证与辅助梯度，发布 checkpoint
    Note over Native,Server: 训练完成后切换独立推理服务
    Server->>Server: 加载 checkpoint 与处理器
    Sim->>Server: ZeroMQ get_action 最小观测
    Server-->>Sim: 50×8 action_chunk
    Sim->>Sim: 时间集成与 task.take_action
```

依据固定版本的 [官方入口与实现归档](../../sources/repos/sutar.md)，图中以 SmolVLA 的 AuxController/SeededPolicy 为例；GR00T 使用另一个 backend。仿真 Policy 每拍查询并对重叠 chunk 当前步作指数加权，再执行 qpos。真机 30 Hz / 30 步重观测来自论文附录 D，不是已开源 UniVTAC client 的运行保证。

## 实验评测与对比

| 配方 | 视觉基线 | 同架构 TRA | SuTaR |
|---|---:|---:|---:|
| UniVTAC 六任务 SmolVLA | 27.2% | 40.0% | 69.0% |
| UniVTAC 六任务 GR00T | 47.3% | 60.2% | 72.0% |
| 三项真机 GR00T | 26.7% | 49.3% | 62.7% |

- 仿真每任务 50 示范、20k 更新、100 试验、batch 64、chunk 50、7 个相对关节目标 + 绝对夹爪命令；排除两个任务，因此非八项平均。从 TRA 到 SuTaR，Insert Hole 为 50→94%（S）/72→98%（G）；Put Bottle in Shelf 16→18%/35→36%，300 动作预算下仍有限。
- 真机每项 40 示范、25 试验：单臂 UR6 关节 + Xense（立瓶/插杆）、双臂 Tianji 7 DoF + Xense（网线插接）。SuTaR-G 三项 68%/84%/36%，合计 47/75；GR00T 接触相关失败试验 44→9。CF 只统计特定类别、人工标注且为总失败子集。
- 代理随机候选消融仿真 44.0%、真机 52.0%；去掉隐藏状态/速度上下文只留残差为 42.7%/38.7%。作者测试并非独立复现。

## 工程实践

打开官方 [README](https://github.com/FCCYIN/SuTaR) 后按 backend 分 Python 3.12/3.10 与 UniVTAC Isaac Sim 4.5 环境。用下载脚本取单任务 bundle，运行 `scripts/serve.py` 与 `scripts/evaluate.py`；两后端训练及仿真 CLI dry-run 都已本地执行并成功，尚未实跑 CUDA、权重或真实硬件。

12 个仿真 checkpoint 包（2×6）在 HF 非 gated；训练、仿真与模型下载源码已发布，未发现真机示范数据、真机部署脚本或真机权重。根代码 Apache-2.0、SmolVLA 权重 Apache-2.0，GR00T 权重 NVIDIA Open Model License；基座与传感器 encoder 各自许可仍需核对。对照完整 [源码核读](../../sources/repos/sutar.md) 与 [演示页](../../sources/sites/sutar-project.md)。

## 局限与风险

一步 endpoint MSE 改善不保证成功；触觉形变同时包含抓取与外界接触，仍会误判，网线任务成功率仅 36%。训练需要额外策略 forward、代理与搜索；论文未给足以量化通用训练加速/实机推理时延的数据。当前 task-specific 权重不是跨任务通用 checkpoint；模型与评测协议依赖特定 UniVTAC 和设备。

## 结论

主要贡献是通过真实策略响应验证，构造中间触觉残差监督，而不是单纯增加触觉模态。

- 测量相同部署架构的 TRA 对照，先区分触觉信号收益与训练目标收益。
- 四层候选搜索的额外成本留在训练阶段，部署无需代理和搜索。
- 检查时间预算和独立物理结果，插孔高成功不代表双臂接头也可靠。
- 复现先从六项仿真单任务 checkpoint 和干运行入口开始，真实部署须补传感器及硬件评测。

## 关联页面

- [接触丰富操作](../concepts/contact-rich-manipulation.md)

- [VLA](../methods/vla.md)：流匹配动作专家与模态接入。
- [机器人操作](../tasks/manipulation.md)：接触阶段、夹持与插装指标。
- [ViTaR](./paper-vitar.md)：另一条冻结基座、视触觉动作残差适配路线；避免与 SuTaR 中层残差混淆。
- [接触操作纵深](../../roadmap/depth-contact-manipulation.md)：Stage 3 接触策略进阶。

## 参考来源

- [论文通读](../../sources/papers/sutar-arxiv-2612-40558.md)
- [项目页核查](../../sources/sites/sutar-project.md)
- [官方代码与权重核查](../../sources/repos/sutar.md)

## 推荐继续阅读

- [论文附录 A–D](https://arxiv.org/html/2612.40558v1) 对照 [官方运行及复现指南](https://github.com/FCCYIN/SuTaR/blob/168f1124c13c8473caa4692a8f10dc1ae5617cc5/docs/reproduce.md)。
