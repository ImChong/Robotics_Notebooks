# facebookresearch/partnr-planner

> 来源归档（repo）

- **代码：** <https://github.com/facebookresearch/partnr-planner>
- **核对快照：** [`ddfff19`](https://github.com/facebookresearch/partnr-planner/tree/ddfff19f4b6c098a31edea4d19e7b75db72433c2)
- **开放状态：** 已开源基准任务、仿真扩展接口、`habitat_llm` 多智能体规划与评估代码及微调脚本。
- **核对范围：** `README.md`、`habitat_llm/examples/planner_demo.py`、`habitat_llm/evaluation/{evaluation_runner.py,centralized_evaluation_runner.py,decentralized_evaluation_runner.py}`、`habitat_llm/planner/llm_planner.py`。
- **通读：** 已完成

## 核心入口与模块

- 运行入口：`habitat_llm/examples/planner_demo.py:run_eval` → `run_planner(config)`。
- 环境与世界图：`EnvironmentInterface(config, dataset=dataset)` 与 `initialize_perception_and_world_graph()`（注册 Habitat sensors/actions/measures，支持特权或 ConceptGraphs 感知）。
- 评测执行器：`CentralizedEvaluationRunner` / `DecentralizedEvaluationRunner`（继承 `EvaluationRunner`），按 `run_instruction()` 驱动多智能体交替调用 `LLMPlanner.get_next_action()`（`build_tool_grammar()` 受限文法解码）并执行底层技能与步进环境。

## 对 wiki 的映射

- [`wiki/entities/paper-agentic-2411-00081.md`](../../wiki/entities/paper-agentic-2411-00081.md)
