# tenplusgood/A-Harness

- **URL：** <https://github.com/tenplusgood/A-Harness>
- **项目页：** <https://tenplusgood.github.io/a-harness-page/>
- **通读：** 已完成
- **核对范围：** 通读 `tenplusgood/A-Harness@37d2be14` 的 `README.md` 与 `agent.py`（`detect_affordance` 检索 `MemoryManager`、`_call_llm_with_tools` 工具编排 `SkillRegistry`、`_evaluate_source_reliability` / `_build_detection_verification_message` 验证门控与反思重试）。

## 运行入口核对

- **提交及入口：** [`tenplusgood/A-Harness@37d2be14`](https://github.com/tenplusgood/A-Harness/tree/37d2be149940871c6358c6fe7e49397418779ca7) · [`agent.py`](https://github.com/tenplusgood/A-Harness/blob/37d2be149940871c6358c6fe7e49397418779ca7/agent.py)
- **核对结果：** `agent.py` 提供 `detect_affordance(image_path, task)` 主入口，检索双层记忆（历史经验与常识模板），经 `_call_llm_with_tools` 调度 `SkillRegistry`（检测、SAM2 分割、搜索/想象等），由检测验证与来源可信度检查触发有界重试。
- **对应条目：** [A-Harness](../../wiki/entities/paper-aff-2605-00663-affordance-agent-harness-verification-gated-skill-orches.md)
