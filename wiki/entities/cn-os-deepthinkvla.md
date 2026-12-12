---
type: entity
tags: [repo, china-embodied-opensource, open-source, project]
status: complete
updated: 2026-12-12
related:
  - ../overview/china-domestic-embodied-opensource-76-companies-technology-map.md
  - ../entities/humanoid-motion-intelligence.md
  - ../queries/china-domestic-opensource-424-coverage.md
original: ../../sources/repos/rank500-20261212-491.md
sources:
  - ../../sources/repos/rank500-20261212-491.md
  - ../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md
  - ../../sources/repos/deepthinkvla.md
summary: "面壁智能 开源项目 DeepThinkVLA（VLA/操作模型）：模型在视觉与语言输入到动作输出之间加入与任务执行相关的推理过程，使复杂操作中的目标、状态和动作序列能够显式关联。…"
institutions:
  - modelbest
---

# DeepThinkVLA

## 一句话定义

**DeepThinkVLA** 是 [面壁智能](https://github.com/OpenBMB) 公开的 **VLA/操作模型** 开源项目：模型在视觉与语言输入到动作输出之间加入与任务执行相关的推理过程，使复杂操作中的目标、状态和动作序列能够显式关联。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| SDK | Software Development Kit | 真机控制与状态读取接口 |
| RL | Reinforcement Learning | 强化学习训练与策略优化 |
| VLA | Vision-Language-Action | 视觉–语言–动作统一策略 |
| Sim2Real | Simulation to Real | 仿真策略迁移真机 |
| URDF | Unified Robot Description Format | 机器人描述与仿真资产 |

## 为什么重要

- 收录于 [国内具身智能开源全景（76 家 · 424 项）](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md) 的 **第二层** 分组。
- 与 [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md) 同源策展；本页为 **独立详情节点**，便于从公司清单跳到机制与入口说明。

## 核心原理

| 字段 | 内容 |
|------|------|
| 机构 | 面壁智能 |
| 类别 | VLA/操作模型 |
| 官方组织 | https://github.com/OpenBMB |

## 原文边界核对

训练说明将产生推理与动作的 SFT 冷启动和基于稀疏成功奖励的 GRPO 后训练分开；LIBERO Plus 有独立评测仓。

不能把验证时策略收益归因于新增某一模块而不检查训练数据、基线和消融。

## 工程实践

1. 从官方 GitHub/Gitee 组织检索 `DeepThinkVLA` 仓库并核对 README 许可与依赖。
2. 对照本库 [424 项覆盖索引](../queries/china-domestic-opensource-424-coverage.md) 查看同公司其它入口是否共用训练/部署链路。
3. 若与既有方法页（如 RL 框架、VLA、SDK）主题相同，优先读关联页中的「开源入口」小节，避免重复维护平行叙事。

## 局限与风险

- 公众号清单为 **策展快照**（2026-09-06）；仓库更名、归档或许可证变化须回官方组织页核实。
- 本轮按固定提交核对公开资料；不将文档示例视为独立复现。

## 源码运行时序图

入口：评估 `bash scripts/eval.sh`（实际执行 `python -m experiments.run_libero_eval --pretrained_checkpoint ... --task_suite_name libero_10`）。SFT 入口为 `scripts/finetune.sh`（`deepspeed src/train.py`），RL 入口为 `scripts/run_deepthinkvla_rl.sh`（`python -m verl.trainer.main_ppo`），图中以评估推理链路为主，后两者在末尾简要画出。

```mermaid
sequenceDiagram
    participant EV as src/experiments/run_libero_eval.py
    participant U as experiments/deepthinkvla_utils.py
    participant M as sft/modeling_deepthinkvla.py DeepThinkVLA
    participant L as LIBERO env (get_libero_env)
    participant TR as src/train.py + sft/sft_runner.py
    participant RL as verl.trainer.main_ppo + RayTrainer
    participant RO as verl/workers/rollout/rob_rollout.py RobHFRollout
    EV->>U: get_vla(cfg)，DeepThinkVLA.from_pretrained 并加载动作反归一化统计
    EV->>L: get_libero_env(task) 并 env.reset()
    loop 每个控制步
        EV->>L: 前 num_steps_wait 步发送 dummy action 等物体稳定
        EV->>EV: prepare_observation 取主视角与腕部图像并缩放
        alt 动作队列为空
            EV->>U: get_vla_action(vla, processor, obs, task_label)
            U->>M: predict_cot_action(input_ids, pixel_values, attention_mask)
            M->>M: super().generate 自回归生成 CoT
            M->>M: prompt_cot_predict_action 一次前向并行取出动作 token 的 logits
            M-->>U: normalized_actions（NUM_ACTIONS_CHUNK x ACTION_DIM）与 CoT ids
            U-->>EV: Unnormalize_Action 后的动作块 + CoT 文本
        end
        EV->>EV: binarize_gripper_action
        EV->>L: env.step(action)
    end
    TR->>M: SFT：LiberoDataset + DeepThinkVLATrainer.train()
    RL->>RO: generate_sequences，经 generate_action_verl 采样 CoT 与动作并在 env_worker 中与 LIBERO 交互
    RL->>RL: compute_log_prob，compute_advantage（GRPO），update_actor
```

图依据：OpenBMB/DeepThinkVLA@ff271e7，读过 `README.md`、`scripts/eval.sh`、`scripts/finetune.sh`、`scripts/run_deepthinkvla_rl.sh`、`src/experiments/run_libero_eval.py`、`src/experiments/deepthinkvla_utils.py`、`src/sft/modeling_deepthinkvla.py`、`src/sft/sft_runner.py`、`src/train.py`、`src/verl/trainer/main_ppo.py`、`src/verl/trainer/ppo/ray_trainer.py`、`src/verl/workers/rollout/rob_rollout.py`；SFT 与 RL 部分只读了入口与调用骨架，未逐行核对内部实现。

## 关联页面

- [国内具身开源全景技术地图](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)
- [HMI 开源项目主表导读](../queries/hmi-opensource-projects-coverage.md)
- [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md)

- [视觉–语言–动作模型](../methods/vla.md)：了解视觉、语言与动作接口。
- [机器人策略学习流程](../methods/robot-policy-learning.md)：对照策略输入、训练与评估。

## 参考来源

- [固定一手资料核对](../../sources/repos/rank500-20261212-491.md)

- [DeepThinkVLA 源码归档](../../sources/repos/deepthinkvla.md)（<https://github.com/OpenBMB/DeepThinkVLA>）

- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)
- 源码核对（2026-11-02）：OpenBMB/DeepThinkVLA@ff271e7，读过 README.md、scripts/eval.sh、scripts/finetune.sh、scripts/run_deepthinkvla_rl.sh、src/experiments/run_libero_eval.py、src/experiments/deepthinkvla_utils.py、src/sft/modeling_deepthinkvla.py、src/sft/sft_runner.py、src/train.py、src/verl/trainer/main_ppo.py、src/verl/trainer/ppo/ray_trainer.py、src/verl/workers/rollout/rob_rollout.py；时序图依据以上文件，未运行代码。

## 推荐继续阅读

- [面壁智能 官方组织](https://github.com/OpenBMB)
