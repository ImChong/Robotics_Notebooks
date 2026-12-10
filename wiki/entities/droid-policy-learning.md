---
type: entity
tags: [vla, world-model, imitation-learning, hmi-opensource-table, repo, berkeley]
status: complete
updated: 2026-07-30
summary: "DROID Policy Learning：在robomimic基础上增加DROID的RLDS数据读取、训练和评测流程，并保留可选真实机器人控制接口；它把大规模异构真实示范转成可训练批次，是复现DROID策略学习的数据层入口。"
related:
  - ../methods/vla.md
  - ../methods/imitation-learning.md
  - ../entities/humanoid-motion-intelligence.md
  - ../queries/hmi-opensource-projects-coverage.md
sources:
  - ../../sources/repos/droid-policy-learning.md
  - ../../sources/repos/humanoid-motion-intelligence.md
original: ../../sources/repos/droid-policy-learning.md
---

# DROID Policy Learning

[DROID Policy Learning](https://github.com/droid-dataset/droid_policy_learning) 收录于具身智能研究室 [开源项目主表](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E5%BC%80%E6%BA%90%E9%A1%B9%E7%9B%AE%E4%B8%BB%E8%A1%A8.md) 的「世界模型、VLA与Agent」分组，是本库为该入口建立的独立详情节点。

## 一句话定义

在robomimic基础上增加DROID的RLDS数据读取、训练和评测流程，并保留可选真实机器人控制接口；它把大规模异构真实示范转成可训练批次，是复现DROID策略学习的数据层入口。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| DROID | DROID | DROID Policy Learning 相关缩写，详见正文 |
| VLA | Vision-Language-Action | 视觉语言条件动作策略 |
| IL | Imitation Learning | 从示范学习控制 |
| WM | World Model | 预测未来观测/状态的模型 |

## 为什么重要

- **主表工程定位清晰**：该条目被放在「世界模型、VLA与Agent」下，说明它服务的是这条人形运动智能问题链上的具体环节，而不是泛泛的链接收藏。
- **可对照开源边界**：主表已概括其可复现范围（训练/推理/部署或仅方法页）；选型时应先读本页「开源状态」，再回官方 README / 项目页核对许可证与平台支持。
- **便于知识库交叉引用**：独立节点让路线图、对比页与 ingest 日志可以稳定链接，避免只在策展列表里「点名」却无法下钻。

## 核心原理

### 在技术路线中的位置

| 字段 | 内容 |
|------|------|
| 主表分组 | 世界模型、VLA与Agent |
| 官方入口 | https://github.com/droid-dataset/droid_policy_learning |
| 开源状态（据主表） | 已开源（以官方仓库 README 为准） |

主表给出的技术定位可压缩为：

> 在robomimic基础上增加DROID的RLDS数据读取、训练和评测流程，并保留可选真实机器人控制接口；它把大规模异构真实示范转成可训练批次，是复现DROID策略学习的数据层入口。

阅读时建议抓住三点：**(1) 输入是什么数据或观测；(2) 输出是参考轨迹、策略、数据还是中间件能力；(3) 公开材料能否支撑训练/部署复现。**

### 流程直觉（对照主表叙事）

```mermaid
flowchart LR
  A["上游数据 / 观测 / 配置"] --> B["DROID Policy Learning"]
  B --> C["下游策略 / 部署 / 评测"]
```

具体模块边界以官方文档为准；本页不替代 README。

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant Cfg as droid_runs_language_conditioned_rlds.py
  participant Train as robomimic/scripts/train.py
  participant RLDS as octo / rlds_utils.py
  participant Algo as algo_factory (DiffusionPolicyUNet)
  participant TrainUtil as TrainUtils.run_epoch (train_utils.py)

  Cfg->>Train: 生成 config 并启动 train(config, device)
  Train->>RLDS: make_dataset_from_rlds(filter_success, droid_dataset_transform)
  RLDS->>RLDS: combine_dataset_statistics & make_interleaved_dataset
  RLDS->>Train: dataset.map(robomimic_transform) -> TorchRLDSDataset / DataLoader
  Train->>Algo: algo_factory(...) 初始化策略网络 (如 DiffusionPolicyUNet)
  loop 每个训练 epoch
    Train->>TrainUtil: TrainUtils.run_epoch(model, train_loader, ...)
    TrainUtil->>RLDS: next(data_loader_iter) 拉取 RLDS 批次
    TrainUtil->>Algo: process_batch_for_training() & postprocess_batch_for_training()
    TrainUtil->>Algo: model.train_on_batch(input_batch, epoch) 执行前向与反向更新
    TrainUtil->>TrainUtil: model.log_info(info) 记录指标
  end
```

核对源码：`droid-dataset/droid_policy_learning`（`master` 分支）`robomimic/scripts/config_gen/droid_runs_language_conditioned_rlds.py`、`robomimic/scripts/train.py`、`robomimic/utils/rlds_utils.py`、`robomimic/utils/train_utils.py` 与 `robomimic/algo/diffusion_policy.py`（注：真机评测由 README 指引在 `droid-dataset/droid` 仓运行 `scripts/evaluation/evaluate_policy.py`）。

## 工程实践

1. **先核入口类型**：若是 GitHub/Gitee 仓库，从 README 的安装、训练与部署章节入手；若是项目页/论文，先确认是否已挂代码或权重。
2. **对齐本体与接口**：人形项目需核对关节顺序、控制频率、观测契约与仿真后端（Isaac / MuJoCo 等）是否与本机栈一致。
3. **按主表定位做消融**：主表强调的可分拆实验切口（例如只换重定向约束、只换部署层）应优先验证，避免一上来全链路重训。
4. **记录开源边界**：若仅有权重、Sim2Sim 或说明文档，不要假设训练管线可复现。

| 检查项 | 建议 |
|--------|------|
| 许可与星标时效 | 以官方仓库页面为准 |
| 支持机器人 / 仿真 | 读 assets 与 task 配置 |
| 真机入口 | 查找 SDK、ROS、ONNX/JIT 导出说明 |

## 局限与风险

- **主表是策展摘要**：细节、指标与许可以一手来源为准；本页只做知识库节点与导航。
- **开源状态可能变化**：标为待发布的项目后续可能放码；已开源仓库也可能拆分或迁移路径。
- **不要与同名论文页混淆**：若本库另有 `paper-*` 深读页，以论文页承载方法细节，本实体页侧重工程入口与选型。

## 关联页面

- [vla](../methods/vla.md)
- [imitation-learning](../methods/imitation-learning.md)
- [Humanoid Motion Intelligence](./humanoid-motion-intelligence.md)
- [开源主表覆盖索引](../queries/hmi-opensource-projects-coverage.md)

## 参考来源

- [DROID Policy Learning 来源归档](../../sources/repos/droid-policy-learning.md)
- [Humanoid Motion Intelligence 仓库归档](../../sources/repos/humanoid-motion-intelligence.md)
- [开源项目主表（上游）](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E5%BC%80%E6%BA%90%E9%A1%B9%E7%9B%AE%E4%B8%BB%E8%A1%A8.md)

## 推荐继续阅读

- [官方入口](https://github.com/droid-dataset/droid_policy_learning)
- [Humanoid Motion Intelligence 知识库实体页](./humanoid-motion-intelligence.md)
