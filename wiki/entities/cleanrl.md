---
type: entity
tags: [sim2real, tooling, deployment, hmi-opensource-table, repo, linux-foundation]
status: complete
updated: 2026-12-10
original: ../../sources/repos/cleanrl.md
summary: "CleanRL：把每个强化学习算法压缩到单文件训练实现，显式展示采样、优势估计、损失和日志过程；它更适合审阅PPO等算法的真实计算顺序、制作最小复现和排查框架封装造成的差异。"
related:
  - ../concepts/sim2real.md
  - ../entities/isaac-lab.md
  - ../concepts/cartpole.md
  - ../entities/humanoid-motion-intelligence.md
  - ../queries/hmi-opensource-projects-coverage.md
sources:
  - ../../sources/repos/cleanrl.md
  - ../../sources/repos/humanoid-motion-intelligence.md
---

# CleanRL

[CleanRL](https://github.com/vwxyzjn/cleanrl) 收录于具身智能研究室 [开源项目主表](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E5%BC%80%E6%BA%90%E9%A1%B9%E7%9B%AE%E4%B8%BB%E8%A1%A8.md) 的「工程与实机部署」分组，是本库为该入口建立的独立详情节点。

## 一句话定义

把每个强化学习算法压缩到单文件训练实现，显式展示采样、优势估计、损失和日志过程；它更适合审阅PPO等算法的真实计算顺序、制作最小复现和排查框架封装造成的差异。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Sim2Real | Simulation to Real | 仿真到真机部署主线 |
| RL | Reinforcement Learning | 训练与评测常用框架 |
| API | Application Programming Interface | 仿真/中间件编程接口 |
| SDK | Software Development Kit | 真机与工具链开发套件 |

## 为什么重要

- **主表工程定位清晰**：该条目被放在「工程与实机部署」下，说明它服务的是这条人形运动智能问题链上的具体环节，而不是泛泛的链接收藏。
- **可对照开源边界**：主表已概括其可复现范围（训练/推理/部署或仅方法页）；选型时应先读本页「开源状态」，再回官方 README / 项目页核对许可证与平台支持。
- **便于知识库交叉引用**：独立节点让路线图、对比页与 ingest 日志可以稳定链接，避免只在策展列表里「点名」却无法下钻。

## 核心原理

### 在技术路线中的位置

| 字段 | 内容 |
|------|------|
| 主表分组 | 工程与实机部署 |
| 官方入口 | https://github.com/vwxyzjn/cleanrl |
| 开源状态（据主表） | 已开源（以官方仓库 README 为准） |

主表给出的技术定位可压缩为：

> 把每个强化学习算法压缩到单文件训练实现，显式展示采样、优势估计、损失和日志过程；它更适合审阅PPO等算法的真实计算顺序、制作最小复现和排查框架封装造成的差异。

阅读时建议抓住三点：**(1) 输入是什么数据或观测；(2) 输出是参考轨迹、策略、数据还是中间件能力；(3) 公开材料能否支撑训练/部署复现。**

### 流程直觉（对照主表叙事）

```mermaid
flowchart LR
  A["上游数据 / 观测 / 配置"] --> B["CleanRL"]
  B --> C["下游策略 / 部署 / 评测"]
```

具体模块边界以官方文档为准；本页不替代 README。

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

## 源码运行时序图

入口：`uv run python cleanrl/ppo.py --seed 1 --env-id CartPole-v0 --total-timesteps 50000`（README「Get started」所列命令；未加 `--track` 时不走 wandb 分支）。下图是 `cleanrl/ppo.py` 的 `__main__` 训练主流程，仓库内其他单文件算法结构类似，但未逐一核对。
```mermaid
sequenceDiagram
    autonumber
    participant U as 用户
    participant PPO as cleanrl/ppo.py __main__
    participant TY as tyro.cli Args
    participant TB as SummaryWriter TensorBoard
    participant ENV as gym.vector.SyncVectorEnv
    participant MK as make_env thunk
    participant AG as Agent nn.Module
    participant ADAM as optim.Adam

    U->>PPO: uv run python cleanrl/ppo.py --env-id ...
    PPO->>TY: tyro.cli(Args) 解析命令行
    PPO->>PPO: 计算 batch_size、minibatch_size、num_iterations、run_name
    PPO->>TB: SummaryWriter(runs/run_name)
    PPO->>ENV: 用 num_envs 个 make_env 创建向量环境
    ENV->>MK: 逐个调用 thunk
    MK-->>ENV: gym.make 后加 RecordEpisodeStatistics
    PPO->>AG: Agent(envs) 并创建 Adam
    PPO->>ENV: envs.reset(seed)
    loop 每个 iteration
        opt anneal_lr 为真
            PPO->>ADAM: 按线性衰减更新 param_groups lr
        end
        loop 每个 rollout step（num_steps）
            PPO->>AG: get_action_and_value(next_obs)（no_grad）
            AG-->>PPO: action、logprob、value 写入缓冲区
            PPO->>ENV: envs.step(action)
            ENV-->>PPO: obs、reward、terminations、truncations、infos
            opt infos 含 episode 统计
                PPO->>TB: charts/episodic_return、episodic_length
            end
        end
        PPO->>AG: get_value(next_obs)，作为自举值
        PPO->>PPO: 反向递推 GAE 得到 advantages，returns = advantages + values
        loop update_epochs 轮
            loop 每个 minibatch
                PPO->>AG: get_action_and_value(b_obs 小批量, b_actions)
                AG-->>PPO: newlogprob、entropy、newvalue
                PPO->>PPO: 计算 ratio、裁剪后的 pg_loss、v_loss 与熵项
                PPO->>ADAM: zero_grad、loss.backward、clip_grad_norm_、step
            end
            opt approx_kl 超过 target_kl
                PPO->>PPO: 提前结束 epoch 循环
            end
        end
        PPO->>TB: losses/*、charts/learning_rate、SPS
    end
    PPO->>TB: writer.close()
```

图依据：cleanrl/cleanrl@fe8d8a0，实际读过 `README.md`（Get started 命令）与 `cleanrl/ppo.py`（`__main__` 至 `writer.close()` 全段，`Agent`、`make_env` 定义）。未运行代码。

## 关联页面

- [sim2real](../concepts/sim2real.md)
- [isaac-lab](../entities/isaac-lab.md)
- [Cartpole 问题](../concepts/cartpole.md) — CleanRL 单文件 PPO 常用的 Gymnasium CartPole 对照任务
- [Humanoid Motion Intelligence](./humanoid-motion-intelligence.md)
- [开源主表覆盖索引](../queries/hmi-opensource-projects-coverage.md)
- [PPO（Proximal Policy Optimization）](../methods/ppo.md) — 对照单文件实现中的采样、优势估计与裁剪损失顺序。
- [Generalized Advantage Estimation (GAE)](../methods/gae.md) — 把 PPO 示例中的优势递推与终止状态 bootstrap 处理对应到公式。

## 参考来源

- [CleanRL 来源归档](../../sources/repos/cleanrl.md)
- [Humanoid Motion Intelligence 仓库归档](../../sources/repos/humanoid-motion-intelligence.md)
- [开源项目主表（上游）](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E5%BC%80%E6%BA%90%E9%A1%B9%E7%9B%AE%E4%B8%BB%E8%A1%A8.md)
- 源码核对（2026-11-02）：vwxyzjn/cleanrl@fe8d8a0，读过 `README.md`、`cleanrl/ppo.py`；时序图依据以上文件，未运行代码。

## 推荐继续阅读

- [官方入口](https://github.com/vwxyzjn/cleanrl)
- [Humanoid Motion Intelligence 知识库实体页](./humanoid-motion-intelligence.md)
