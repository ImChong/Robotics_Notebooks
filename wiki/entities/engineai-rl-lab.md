---
original: ../../sources/notes/inbound-health-200-r168-engineai-rl-lab.md
type: entity
tags: [whole-body-tracking, humanoid, rl, hmi-opensource-table, repo, engineai]
status: complete
updated: 2026-12-12
summary: "engineai_rl_lab：单段参考轨迹进入Isaac Lab的PPO跟踪任务，PM01与T800配置特权Critic、失败片段采样和全身奖励。T800额外随机化执行延迟，导出的MNN策略可接配套SDK，但仓库没有VAE与扩散阶段。"
related:
  - ../concepts/whole-body-control.md
  - ../methods/beyondmimic.md
  - ../entities/humanoid-motion-intelligence.md
  - ../queries/hmi-opensource-projects-coverage.md
sources:
  - ../../sources/notes/inbound-health-200-r168-engineai-rl-lab.md
  - ../../sources/repos/engineai-rl-lab.md
  - ../../sources/repos/humanoid-motion-intelligence.md
  - ../../sources/repos/engineai_rl_lab.md
---

# engineai_rl_lab

[engineai_rl_lab](https://github.com/engineai-robotics/engineai_rl_lab) 收录于具身智能研究室 [开源项目主表](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E5%BC%80%E6%BA%90%E9%A1%B9%E7%9B%AE%E4%B8%BB%E8%A1%A8.md) 的「动作跟踪与全身控制」分组，是本库为该入口建立的独立详情节点。

## 一句话定义

单段参考轨迹进入Isaac Lab的PPO跟踪任务，PM01与T800配置特权Critic、失败片段采样和全身奖励。T800额外随机化执行延迟，导出的MNN策略可接配套SDK，但仓库没有VAE与扩散阶段。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WBT | Whole-Body Tracking | 全身跟踪参考动作 |
| RL | Reinforcement Learning | 学习跟踪与恢复策略 |
| DoF | Degrees of Freedom | 机器人可控关节自由度 |
| Sim2Sim | Simulation to Simulation | 跨引擎验证策略鲁棒性 |

## 为什么重要

- **主表工程定位清晰**：该条目被放在「动作跟踪与全身控制」下，说明它服务的是这条人形运动智能问题链上的具体环节，而不是泛泛的链接收藏。
- **可对照开源边界**：主表已概括其可复现范围（训练/推理/部署或仅方法页）；选型时应先读本页「开源状态」，再回官方 README / 项目页核对许可证与平台支持。
- **便于知识库交叉引用**：独立节点让路线图、对比页与 ingest 日志可以稳定链接，避免只在策展列表里「点名」却无法下钻。

## 核心原理

### 在技术路线中的位置

| 字段 | 内容 |
|------|------|
| 主表分组 | 动作跟踪与全身控制 |
| 官方入口 | https://github.com/engineai-robotics/engineai_rl_lab |
| 开源状态（据主表） | 已开源（以官方仓库 README 为准） |

主表给出的技术定位可压缩为：

> 单段参考轨迹进入Isaac Lab的PPO跟踪任务，PM01与T800配置特权Critic、失败片段采样和全身奖励。T800额外随机化执行延迟，导出的MNN策略可接配套SDK，但仓库没有VAE与扩散阶段。

阅读时建议抓住三点：**(1) 输入是什么数据或观测；(2) 输出是参考轨迹、策略、数据还是中间件能力；(3) 公开材料能否支撑训练/部署复现。**

### 流程直觉（对照主表叙事）

```mermaid
flowchart LR
  A["上游数据 / 观测 / 配置"] --> B["engineai_rl_lab"]
  B --> C["下游策略 / 部署 / 评测"]
```

具体模块边界以官方文档为准；本页不替代 README。

## 源码运行时序图

以下时序图依据官方仓库 `main` 分支源码核对绘制（`scripts/tracking/train.py`、`scripts/tracking/play.py`、`scripts/amp/train.py`、`scripts/amp/play.py`、`source/engineai_rl_lab/engineai_rl_lab/utils/my_on_policy_runner.py`、`source/engineai_rl_lab/engineai_rl_lab/utils/exporter.py` 及 `README_EN.md`）。

```mermaid
sequenceDiagram
  autonumber
  participant CLI as 训练/回放脚本 (scripts/{tracking,amp}/{train,play}.py)
  participant SIM as Isaac Sim (AppLauncher)
  participant ENV as Gym + RslRlVecEnvWrapper
  participant RUN as MotionOnPolicyRunner / OnPolicyRunner
  participant EXP as exporter.py + MNN.tools.mnnconvert

  CLI->>SIM: AppLauncher(args_cli) 启动 Isaac Sim 与 Hydra task 配置
  CLI->>ENV: gym.make(args_cli.task) 并用 RslRlVecEnvWrapper 包装
  CLI->>RUN: 初始化 Runner (Tracking 用 MotionOnPolicyRunner，AMP 用 OnPolicyRunner)
  loop 训练阶段 (train.py)
    RUN->>ENV: learn() 采样并行环境观测与奖励
    ENV-->>RUN: 返回 obs / rewards / dones
    RUN->>RUN: 更新 PPO 策略并保存 model_*.pt (Tracking+wandb 时同步导出 ONNX)
  end
  CLI->>RUN: play.py 调用 ppo_runner.load(resume_path) 与 get_inference_policy()
  RUN->>EXP: export_motion_policy_as_onnx() 或 export_policy_to_onnx() 生成 policy.onnx
  EXP->>EXP: subprocess 调用 python -m MNN.tools.mnnconvert -f ONNX 转为 policy.mnn
  loop 评测回放 (play.py)
    CLI->>ENV: actions = policy(obs) -> env.step(actions)
    ENV-->>CLI: 更新 Isaac Lab 仿真帧
  end
```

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

- [PPO（Proximal Policy Optimization）](../methods/ppo.md) — 单段参考跟踪使用 PPO；特权 Critic、失败采样和执行延迟随机化属于环境与训练设计。

- [whole-body-control](../concepts/whole-body-control.md)
- [beyondmimic](../methods/beyondmimic.md)
- [Humanoid Motion Intelligence](./humanoid-motion-intelligence.md)
- [开源主表覆盖索引](../queries/hmi-opensource-projects-coverage.md)

## 参考来源

- [一手资料核对](../../sources/notes/inbound-health-200-r168-engineai-rl-lab.md)。作者说明开发基于 Isaac Lab 2.3.2 指定提交，并把大型资产下载与 Python 包安装分开；PM01 与 T800 各有训练环境。 不把不同 Isaac 版本视为即插即用；训练环境、参考动作结构和 MuJoCo 重放均须匹配。

- [engineai_rl_lab 源码归档](../../sources/repos/engineai_rl_lab.md)（<https://github.com/engineai-robotics/engineai_rl_lab>）

- [engineai_rl_lab 来源归档](../../sources/repos/engineai-rl-lab.md)
- [Humanoid Motion Intelligence 仓库归档](../../sources/repos/humanoid-motion-intelligence.md)
- [开源项目主表（上游）](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E5%BC%80%E6%BA%90%E9%A1%B9%E7%9B%AE%E4%B8%BB%E8%A1%A8.md)

## 推荐继续阅读

- [官方入口](https://github.com/engineai-robotics/engineai_rl_lab)
- [Humanoid Motion Intelligence 知识库实体页](./humanoid-motion-intelligence.md)
