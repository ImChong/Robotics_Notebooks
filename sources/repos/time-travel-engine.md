# Time Travel Engine 官方公开代码与数据核查

- **原文：** <https://github.com/LilTiger/Time-Travel-Engine/tree/a7bdb6aed959984ed90053ef7cb776f281719c00>
- **论文：** <https://aclanthology.org/2026.findings-emnlp.417/>
- **通读：** 已完成
- **核对范围：** README、固定文件树、六个 Python 文件的入口和关键实现、六个 JSONL 逐行解析。未运行大模型或完整实验。
- **入库日期：** 2026-12-30

固定树13个文件（README、六脚本、六数据文件），无LICENSE、无固定依赖锁、无完整历史语料data/cleaned、无预训练分类器、无公开新LLM权重。README 默认基础模型 Qwen/Qwen2.5-14B，可设 TTE_MODEL_PATH。二语言 prompts 50+50；epistemic、causal、mismatch各100；cross_temporal_expressions 200，共600非空 JSONL 行，逐行成功解析。参考实体列表非穷尽事实来源。

| 入口 | 核查 |
|---|---|
| time_vector_extraction.py | load_style_samples 寻找 data/cleaned，不存在则空；classifier缺失禁用漂移判断；run_vector_extraction 默认 method_a_caa / method_c_cmp 和 layer_selection |
| fit_time_cmp | PCA后逐维 np.polyfit deg=2，对0–3四锚点拟合，不保证锚点精确通过；函数 method_f_enscmp 默认 alpha=.6，论文写.7，默认主入口不调用 |
| shared_config.py | SharedModulator 注册 forward hook，unit vec×batch/token mean L2×strength；输出 dtype 恢复，不更新模型权重 |
| style_control_validation.py | 默认 CMP，ClassifierManager 查找 char n-gram pkl/vectorizer；文件未随仓库发布，需自行准备 |
| world_knowledge_validation.py | CPC 按候选实体条件log-prob评分，top2差<0.3弃判；有效实体 LEAK/IN_SCOPE 分别归一化，空集两者返回0 |
| disentangle_verification.py | StyleOrthogonalizer 与 CPCScorer，风格对照 |
| crosslingual_transfer_validation.py | ProcrustesAligner 及跨语境 CPC；直接与对齐分离 |

共享 compute_flr_pr_from_judgments 的 PR 字段只在提供 gold_set 时按 gold 命中计，实际三个验证脚本使用 in_scope_count/valid_count 作为 CPC PR；不能混用 helper 的 gold PR 和 CPC PR。模拟测试覆盖 in scope、future leak、margin歧义、空分数、混合分母、全歧义空有效集六项均通过，六份Python AST解析成功。无独立模型运行；全文实验仍需自行配齐未公开语料与产物。论文称条款见GitHub，但固定公开树未见许可证文件，复用和再分发前须确认作者及第三方模型/语料条款。

- [论文归档](../papers/time-travel-engine-emnlp-2026.md)
