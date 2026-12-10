# SgtVincent/EMOS

- **URL：** <https://github.com/SgtVincent/EMOS>
- **项目页：** <https://emos-project.github.io/>
- **通读：** 已完成
- **核对范围：** 通读 `SgtVincent/EMOS@e9501db4` 的 `README.md`、`habitat-mas/README.md` 与 `habitat-mas/habitat_mas/agents/crab_core.py`（基于 Habitat-Lab 3.0 与 Habitat-Sim v0.3.1 的多智能体运行命令、Robot Resume 数据结构与 Crab Action 接口）。

## 运行入口核对

- **提交及入口：** [`SgtVincent/EMOS@e9501db4`](https://github.com/SgtVincent/EMOS/tree/e9501db45d634b087bf5d1a14228266685e8feeb) · [`habitat-mas/README.md`](https://github.com/SgtVincent/EMOS/blob/e9501db45d634b087bf5d1a14228266685e8feeb/habitat-mas/README.md)、[`habitat-mas/habitat_mas/agents/crab_core.py`](https://github.com/SgtVincent/EMOS/blob/e9501db45d634b087bf5d1a14228266685e8feeb/habitat-mas/habitat_mas/agents/crab_core.py)
- **核对结果：** 通过 `python -u -m habitat_baselines.run --config-name=social_rearrange/llm_spot_drone.yaml habitat_baselines.evaluate=True` 启动 Habitat-MAS 评测；`habitat_mas/agents/` 通过 `crab_core.Action` 将导航/移动/机械臂技能绑定为结构化 JSON schema 供 LLM 智能体调用。
- **对应条目：** [EMOS](../../wiki/entities/paper-agentic-2410-22662.md)
