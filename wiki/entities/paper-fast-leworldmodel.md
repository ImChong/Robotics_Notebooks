---
type: entity
project_id: fast-leworldmodel
arxiv: "2606.26217"
project: https://fast-lewm.github.io/
code: https://github.com/Yuntian-Gao/Fast-LeWorldModel
weights: https://huggingface.co/naiverer/fast-leworldmodel
tags: ["xjtu", "jepa", "world-models", "mpc"]
status: complete
updated: 2026-12-31
summary: "Fast-LeWM 用因果动作前缀编码和共享锚点潜状态并行预测多个未来，减少 CEM 中逐步自回归调用；在四个仿真任务同预算下成功率更高、总规划耗时更低。"
original:
  - ../../sources/papers/fast_leworldmodel_arxiv_2606_26217.md
sources:
  - ../../sources/papers/fast_leworldmodel_arxiv_2606_26217.md
  - ../../sources/repos/fast-leworldmodel.md
  - ../../sources/sites/fast-leworldmodel.md
related:
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../concepts/world-action-models.md
  - ./paper-lewm.md
---
# Fast LeWorldModel（动作前缀并行潜空间规划）

## 一句话定义

Fast-LeWM 用因果动作前缀编码和共享锚点潜状态并行预测多个未来，减少 CEM 中逐步自回归调用；在四个仿真任务同预算下成功率更高、总规划耗时更低。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| JEPA | Joint Embedding Predictive Architecture | 在潜空间预测观测表征 |
| CEM | Cross-Entropy Method | 候选采样与精英分布更新 |
| MPC | Model Predictive Control | 滚动预测优化与再观测 |

## 核心信息

| 项 | 内容 |
|---|---|
| 作者 | Yuntian Gao、Xiangyu Xu |
| 机构 | 西安交通大学（XJTU） |
| 论文版本 | v2 · 2026-09-28 |
| 代码 | [官方仓库](https://github.com/Yuntian-Gao/Fast-LeWorldModel) |
| 许可 | MIT；HF 模型页标注 MIT，训练数据另核许可 |

## 为什么重要

Fast-LeWM 用因果动作前缀编码和共享锚点潜状态并行预测多个未来，减少 CEM 中逐步自回归调用；在四个仿真任务同预算下成功率更高、总规划耗时更低。 这一设计应与直接输出实时关节控制或生成未来像素的模型区分，部署时需核对真实输入输出、评测条件与系统时延。

## 核心原理

共享 ViT 编码当前及未来图像，潜维 192；由当前 latent 投影的状态 token 与动作 token 串联，经 3 层、6 头因果 Transformer 得到各前缀表示。6 层 AdaLN-Zero 残差 MLP 按同一当前 latent 和第 k 个前缀独立预测第 k 步 latent，训练为各预测 MSE 均值加 SIGReg 防表示坍塌。17.9M 参数与 LeWM 18.0M 相当。测试期 CEM 最小化终点 latent 与图像目标 latent 的平方距离；可选一致性项比较一次 25 步预测和先 10 步再 15 步预测，权重 1。

### 流程总览

```mermaid
flowchart LR
  n0["当前图像"] --> n1["共享 ViT 与状态 token"]
  n1["共享 ViT 与状态 token"] --> n2["因果动作前缀编码"]
  n2["因果动作前缀编码"] --> n3["并行 latent predictor"]
  n3["并行 latent predictor"] --> n4["终点目标代价与 CEM"]
  n4["终点目标代价与 CEM"] --> n5["选取动作并重规划"]
```

## 规划评测与 LeWorldModel 基线对比

| 实验 | LeWM | Fast-LeWM | Fast + 一致性 |
|---|---:|---:|---:|
| 四任务单种子平均 SR | 85.8% | 90.5% | 92.0% |
| 7 随机种子平均 SR | 81.2% | 85.7% | 未报 |
| 动力学总耗时，RTX 4090 | 19.7 s | 4.1 s | 11.9 s |
| 完整 CEM 总耗时 | 33.7 s | 16.1 s | 25.7 s |

四任务 Two-Room/Reacher/PushT/Cube；CEM 每迭代 300 个候选、30 精英，动作 skip 5、预测 horizon 5（25 个原始步）。附录 E 明确时间为整个评测负载累计，排除环境步进/渲染；不是一次推理的秒数。消融去密集监督 84.5%，去状态 token 87.0%，仅扩展 LeWM action block 71.0%。50 原始步预测时仍串联两个 5-step latent 段。

上述实验均为作者报告，未独立复现。

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant P0 as eval.py / CEM
  participant P1 as JEPA.get_cost
  participant P2 as JEPA.rollout
  participant P3 as ActionPrefixEmbedder / predict
  participant P4 as criterion
  P0->>P1: 请求 / 输入
  P1->>P2: 编码或检索
  P2->>P3: 批量推演或执行
  P3->>P4: 返回候选或验证
  P4-->>P0: 返回结果
```

该图根据公开运行入口与关键实现路径绘制，未实际执行完整 benchmark。

## 工程实践

训练入口 train.py data=pusht（Hydra，数据为 LeWM H5）；eval.py --config-name=pusht 配 dataset_path/ckpt_path。JEPA.get_cost 编码目标图像后调用 rollout，再 criterion 打分；rollout 将候选 B×S 合并、packed action 拆成 blocks；rollout_steps=1 走 ActionPrefixEmbedder 和 predict，多个 block 段仍循环；可选的一致性分支调用 rollout_action_num_blocks_per_step。HF checkpoint 有公开入口，未下载运行。

## 局限与风险

实验仅仿真，未验证物理机器人闭环。CEM 随 horizon 增长仍需高维连续优化，预测前缀不是任意长程一步预测。代码 README 明确实验 MuJoCo 3.6.0，3.11.0 同结果，但 3.12.0 掉点，复现需固定 simulator/数据版本。

## 结论

Fast-LeWM 用因果动作前缀编码和共享锚点潜状态并行预测多个未来，减少 CEM 中逐步自回归调用；在四个仿真任务同预算下成功率更高、总规划耗时更低。

- 把候选动力学耗时与完整 CEM 时间分开；4.8× 模块提速对应约 2.1× 完整规划提速。
- 并行的是同一锚点出发的前缀，并非所有长程状态无需重规划。
- 优先复现 PushT 等仿真后再考虑真实控制，固定 MuJoCo 版本。

## 关联页面

- [ChangeJEPA](paper-changejepa.md)：改预测和评分空间为任务几何变化，区分首次 CEM 与完整控制延迟。

- [基于模型的强化学习（与本文无奖励 CEM 潜空间规划区分）](../methods/model-based-rl.md)
- [generative-world-models](../methods/generative-world-models.md)
- [world-action-models](../concepts/world-action-models.md)
- [lewm](./paper-lewm.md)

- [对应纵深路线](../../roadmap/depth-wam.md)

## 推荐继续阅读

- [原论文](https://arxiv.org/abs/2606.26217)
- [官方项目页](https://fast-lewm.github.io/)
- [官方实现](https://github.com/Yuntian-Gao/Fast-LeWorldModel)

## 参考来源

- [论文归档](../../sources/papers/fast_leworldmodel_arxiv_2606_26217.md)
- [官方仓库核查](../../sources/repos/fast-leworldmodel.md)
- [项目页核查](../../sources/sites/fast-leworldmodel.md)
