---
type: entity
tags: [sim2real, tooling, deployment, hmi-opensource-table, repo, linux-foundation]
status: complete
updated: 2026-12-10
summary: "LocoMuJoCo：面向运动模仿统一十二种人形与四足模型、每种人形两万余动作样本以及MuJoCo、MJX和MuJoCo Warp后端，并集成PPO、GAIL、AMP与DeepMimic，便于做跨本体算法比较。"
original: ../../sources/repos/humanoid-motion-intelligence.md
sources:
  - ../../sources/repos/loco-mujoco.md
  - ../../sources/repos/humanoid-motion-intelligence.md
related:
  - ../concepts/sim2real.md
  - ../entities/isaac-lab.md
  - ../entities/humanoid-motion-intelligence.md
  - ../queries/hmi-opensource-projects-coverage.md
---

# LocoMuJoCo

[LocoMuJoCo](https://github.com/robfiras/loco-mujoco) 收录于具身智能研究室 [开源项目主表](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E5%BC%80%E6%BA%90%E9%A1%B9%E7%9B%AE%E4%B8%BB%E8%A1%A8.md) 的「工程与实机部署」分组，是本库为该入口建立的独立详情节点。

## 一句话定义

面向运动模仿统一十二种人形与四足模型、每种人形两万余动作样本以及MuJoCo、MJX和MuJoCo Warp后端，并集成PPO、GAIL、AMP与DeepMimic，便于做跨本体算法比较。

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
| 官方入口 | https://github.com/robfiras/loco-mujoco |
| 开源状态（据主表） | 已开源（以官方仓库 README 为准） |

主表给出的技术定位可压缩为：

> 面向运动模仿统一十二种人形与四足模型、每种人形两万余动作样本以及MuJoCo、MJX和MuJoCo Warp后端，并集成PPO、GAIL、AMP与DeepMimic，便于做跨本体算法比较。

阅读时建议抓住三点：**(1) 输入是什么数据或观测；(2) 输出是参考轨迹、策略、数据还是中间件能力；(3) 公开材料能否支撑训练/部署复现。**

### 流程直觉（对照主表叙事）

```mermaid
flowchart LR
  A["上游数据 / 观测 / 配置"] --> B["LocoMuJoCo"]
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


## 源码运行时序图

以下时序图核对自 `robfiras/loco-mujoco`（`master` 分支）示例入口、任务工厂、JAX 算法驱动及双后端核心环境源码：

- [`examples/training_examples/jax_rl/experiment.py`](https://github.com/robfiras/loco-mujoco/blob/master/examples/training_examples/jax_rl/experiment.py)（Hydra 训练脚本）
- [`loco_mujoco/task_factories/imitation_factory.py`](https://github.com/robfiras/loco-mujoco/blob/master/loco_mujoco/task_factories/imitation_factory.py)（`ImitationFactory.make`）
- [`loco_mujoco/algorithms/ppo_jax.py`](https://github.com/robfiras/loco-mujoco/blob/master/loco_mujoco/algorithms/ppo_jax.py)（`PPOJax._train_fn` / `_update_step` / `_env_step`）
- [`loco_mujoco/core/wrappers/mjx.py`](https://github.com/robfiras/loco-mujoco/blob/master/loco_mujoco/core/wrappers/mjx.py)（`LocoMjxWrapper` / `VecEnv` / `LogWrapper`）
- [`loco_mujoco/core/mujoco_base.py`](https://github.com/robfiras/loco-mujoco/blob/master/loco_mujoco/core/mujoco_base.py)（CPU `Mujoco.reset` / `step`）
- [`loco_mujoco/core/mujoco_mjx.py`](https://github.com/robfiras/loco-mujoco/blob/master/loco_mujoco/core/mujoco_mjx.py)（`Mjx.__init__` 含 `use_mjwarp` 分支、`mjx_reset` / `mjx_step`）

```mermaid
sequenceDiagram
    autonumber
    actor User as 开发者
    participant Exp as jax_rl/experiment.py<br/>experiment(config)
    participant Fac as imitation_factory.py<br/>ImitationFactory.make
    participant PPO as algorithms/ppo_jax.py<br/>PPOJax._train_fn
    participant Wrap as wrappers/mjx.py<br/>VecEnv + LocoMjxWrapper
    participant Env as core/mujoco_mjx.py<br/>Mjx(Mujoco)
    participant Phys as mujoco.mjx<br/>(MJX 或 impl='warp')

    User->>Exp: python experiment.py (Hydra 配置)
    Exp->>Fac: TaskFactory.get_factory_cls().make(...)
    Fac->>Env: env_cls(...) 构造环境并加载 Trajectory
    alt use_mjwarp=True
        Env->>Phys: mjx.put_model(self._model, impl='warp') + mjx.make_data(..., impl='warp')
    else use_mjwarp=False
        Env->>Phys: mjx.put_model(self._model) + mjx.put_data(self._model, self._data)
    end
    Fac-->>Exp: env, traj
    Exp->>PPO: PPOJax.init_agent_conf() + init_agent_state() + build_train_fn()
    Exp->>PPO: jax.jit(train_fn)(_rng, agent_state, traj)
    PPO->>Wrap: env.reset(reset_rng, traj) -> jax.vmap(mjx_reset)
    loop _update_step (XLA scan)
        loop _env_step (num_steps 步)
            PPO->>PPO: policy.get_action_and_value(last_obs, train_state, _rng)
            PPO->>Wrap: env.step(env_state, action, traj)
            Wrap->>Env: jax.vmap(mjx_step)
            Env->>Env: _mjx_preprocess_action() -> _mjx_simulation_pre_step()
            loop _inner_loop (_n_intermediate_steps × _n_substeps)
                Env->>Env: _mjx_compute_action()
                Env->>Phys: mjx.step(sys, x)
            end
            Env->>Env: _mjx_create_observation() -> _mjx_reward() -> _mjx_is_done()
            opt state.done 且 auto_reset
                Env->>Env: _mjx_reset_in_step(s, traj)
            end
            Env-->>PPO: obsv, reward, absorbing, done, info, env_state
        end
        PPO->>PPO: _calculate_gae() -> _update_epoch() / _update_minbatch()
    end
```
## 局限与风险

- **主表是策展摘要**：细节、指标与许可以一手来源为准；本页只做知识库节点与导航。
- **开源状态可能变化**：标为待发布的项目后续可能放码；已开源仓库也可能拆分或迁移路径。
- **不要与同名论文页混淆**：若本库另有 `paper-*` 深读页，以论文页承载方法细节，本实体页侧重工程入口与选型。

## 关联页面

- [AMP & HumanX: 判别器驱动的风格学习](../methods/amp-reward.md) — 统一运动模仿环境可比较 AMP 配置，需固定参考动作、本体和判别器观测。
- [DeepMimic: 示例引导的技能学习](../methods/deepmimic.md) — 参考动作跟踪基线应对齐模型、动作表示与奖励，跨后端比较还需检查接触和执行器差异。

- [sim2real](../concepts/sim2real.md)
- [isaac-lab](../entities/isaac-lab.md)
- [Humanoid Motion Intelligence](./humanoid-motion-intelligence.md)
- [开源主表覆盖索引](../queries/hmi-opensource-projects-coverage.md)

## 参考来源

- [LocoMuJoCo 来源归档](../../sources/repos/loco-mujoco.md)
- [Humanoid Motion Intelligence 仓库归档](../../sources/repos/humanoid-motion-intelligence.md)
- [开源项目主表（上游）](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E5%BC%80%E6%BA%90%E9%A1%B9%E7%9B%AE%E4%B8%BB%E8%A1%A8.md)

## 推荐继续阅读

- [官方入口](https://github.com/robfiras/loco-mujoco)
- [Humanoid Motion Intelligence 知识库实体页](./humanoid-motion-intelligence.md)
