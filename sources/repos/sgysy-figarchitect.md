# SGYSY/FigArchitect

- **代码：** https://github.com/SGYSY/FigArchitect
- **项目页：** https://sgysy.github.io/figarchitect/
- **论文：** https://arxiv.org/abs/2612.16979
- **固定版本：** [9e377f7617396c3a3ac818d19072ebe65424a148](https://github.com/SGYSY/FigArchitect/tree/9e377f7617396c3a3ac818d19072ebe65424a148)；pyproject 0.1.0
- **许可：** 仓库根目录及跟踪文件未发现 LICENSE，pyproject 无 license 字段；可公开获取代码不等于明确开源授权，复用前确认许可。
- **核对日期：** 2026-12-28
- **核对范围：** README、pyproject、CLI、_runtime/entrypoint.py、qwen_full.json、chart_tool.py、v10 中 scene commit、critic、best candidate 入口及有关模块；非全仓逐行审计。
- **通读：** 已完成
- **归档：** [论文](../papers/figarchitect_arxiv_2612_16979.md) · [项目页](../sites/figarchitect.md)
- **沉淀到 wiki：** [FigArchitect](../../wiki/entities/paper-figarchitect.md)

## 实际运行入口

Python≥3.11，Node≥22，npm；`figarchitect` 映射 scientific_fig_agent.cli:main。run 输入非空 prompt JSON 与新输出目录；full 等路径在 CLI 要求 image URL，即使某幅图无需图标；native_build_only 不需要 image endpoint，但仍要支持图像输入/工具/流式的 controller。_run 用 local_gateway 产生独立 worker 环境，_worker 安装网关并调用 _runtime.entrypoint.run_workflow，选 qwen/deepseek 策略与 harness；Qwen full 可配48调用、60分钟、2修复，CLI supervisor 90分钟。native-only 与无详细指导固定 Qwen。

v10 _write_scene_with_slot_bindings → _commit_scene_with_slot_bindings 检查规范化对象和精确资产；未完成草稿保留但不能直接交付。_source_critic 核对 SVG/PNG 同一 revision 以及候选清单哈希；_best_exportable_candidate 要求 diagnostics.passed、资产与审阅文件一致、机械稳定，按(critic score, revision)取最大；与 strict_quality_accepted 状态并非同义。

chart_tool.create_chart 只支持 line/scatter/bar，每图1–3序列、每序列1–32个有限坐标对，bbox最小180×130、限制在 component 内。非 schematic 必须引用原 prompt 的原句，所有坐标属于其中数值 token 集；不能证明配对、量纲与科学事实。返回19等数量的原生元素和 spec SHA，调用本身不修改场景，需后续 write/patch 纳入这些元素。

按 README 安装 Python 与 Node 依赖后，官方 check 和 smoke 均通过；离线样例输出640×180 SVG/PNG，rasterization_matches 校验成功，0模型调用；官方 pytest 49/49 通过。另用原始 chart_tool 源码（无 API）合成 4 个断言全部通过：有效两点折线返回19个原生对象、伪造引用拒绝、未引用数值拒绝、越界拒绝。未运行在线生成、付费 API 或基准重评。项目未提供本文全部评测记录、模型权重或完整基准批次归档；现有生成代码与示例不等同完整论文复现。
