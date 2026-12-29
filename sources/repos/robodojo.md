# RoboDojo（官方评测仓库）

> 来源归档

- **标题：** RoboDojo Official Repo
- **类型：** repo / benchmark toolkit（eval-only）
- **组织：** RoboDojo-Benchmark；运营 AI MMLab Club + 学术联盟
- **代码：** <https://github.com/RoboDojo-Benchmark/RoboDojo>
- **主页：** <https://robodojo-benchmark.com/>
- **论文：** <https://arxiv.org/abs/2607.04434>
- **Stars：** ~304（2026-07-27）
- **License：** 根目录 `LICENSE` 与 README 均为 **MIT**（2026-12-27 固定提交，版权声明 2026 RoboDojo Contributors）；旧版 README 非商业文案已移除
- **技术栈徽章：** Python 3.11 · Isaac Sim 5.1 · Isaac Lab 2.3
- **入库日期：** 2026-07-27（2026-12-29 核查固定提交 [`c178b386`](https://github.com/RoboDojo-Benchmark/RoboDojo/tree/c178b386181aba4caeed02c4b64d7df7d8401a38)）
- **核对范围：** 通读 `README.md`、`scripts/robodojo.sh`、`scripts/internal/run_policy_eval.sh` 与 `env/environment/task_env.py`；本次复核新版本 README、LICENSE、`scripts/eval_policy.sh`、`scripts/internal/run_policy_eval.sh`、`env/description_manager/desc_manager.py`、`env/observation_manager/obs_manager.py`、`src/eval_client/eval_env.py` 的观测、动作和回合处理路径。
- **通读：** 已完成
- **一句话说明：** RoboDojo **评测侧**开源仓：Isaac Sim 异构并行仿真客户端、42/18 任务与资产配置、结果汇总；**策略集成与训推**归 [XPolicyLab](https://github.com/XPolicyLab/XPolicyLab)。

## 仓库结构（README）

```text
env/                   simulator backbone and managers
env_cfg/               simulator, scene, robot, and camera configs
task/RoboDojo/         task logic and task YAML configs
scripts/robodojo.sh    public RoboDojo-side eval entry
scripts/eval_policy.sh simulator client launched by XPolicyLab eval.sh
XPolicyLab/            policy server and policy integrations（子模块/对接）
Assets/                downloaded robot, object, material, and layout assets
```

策略侧约定每个 policy 提供：

```text
XPolicyLab/policy/<POLICY_NAME>/eval.sh
XPolicyLab/policy/<POLICY_NAME>/deploy.yml
```

## 能力与任务规模（README / 论文）

| 维度 | 规模 |
|------|------|
| 仿真任务 | **42**（五维：Generalization / Memory / Precision / Long-Horizon / Open） |
| 真机任务 | **18**（本体：Piper X、Piper、ARX X5） |
| 并行仿真 | 异构并行（不同任务/场景/进程并发于 Isaac Sim） |
| 资产 | 刚体 / 铰接 / 可变形物体，配置驱动场景 |

## 对 wiki 的映射

- 实体页：[RoboDojo](../../wiki/entities/robodojo.md) — 统一 sim-and-real 评测、上榜规则、与 XPolicyLab 分工。
- 姊妹仓：[XPolicyLab](./xpolicylab.md)
- 项目页：[robodojo-benchmark.md](../sites/robodojo-benchmark.md)


## Agent 赛道接口（2026-12-29）

- `ObsManager.get_obs()` 包含 `instruction` 及可选 `extra_info.detailed_instruction`；`DescManager` 同一标签绑定解析一对短/详细指令，用相同候选索引返回，避免随机变体错配。
- 真实入口 `scripts/eval_policy.sh`→`src/eval_client/main.py`；`eval_env.py` 动态导入 XPolicyLab policy 的 `eval_one_episode(_batch)`，动作调用经格式检查、步数预算、关节或末端模式与控制序列，评估器单独计算过程与终态。官方 Agent 赛道约束见 [专门规则](../sites/robodojo-agent-track-rule-2026-12-29.md)，公开客户端 API 不代表所有读取能力均可用于提交。
- 官方数据入口：[RoboDojo-Benchmark/RoboDojo](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/tree/main/data)；最新 README 明确是 eval-only，具体模型与策略服务归 XPolicyLab。

- CPU 核验：运行官方 `python scripts/internal/task_inventory.py --check --format json` 与 `--list-dimensions`，识别 54 个可运行配置（42 本体任务 + 12 Generalization 随机变体；Agent 排除 Open 后为 46 配置，而非另有 46 个独立任务），缺少 class/config 均为 0。3 个 shell 入口 `bash -n`、4 个 Python 模块 AST 均通过；以 synthetic 环境和替代 seed 模块实例化原版 DescManager/ObsManager，7 条 CPU 断言通过，确认短/详细指令标签一致及 frequency 与 reset 返回形状。未安装 Isaac Sim、运行模型或执行实体策略；不代表官方评测/安全认证通过。
