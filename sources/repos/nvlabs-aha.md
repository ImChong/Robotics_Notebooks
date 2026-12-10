# NVlabs/AHA

- **URL：** <https://github.com/NVlabs/AHA>
- **项目页：** <https://aha-vlm.github.io/>
- **通读：** 已完成
- **核对范围：** 通读 `NVlabs/AHA@0d39c059` 的 `README.md`、`aha/Data_Generation/rlbench-failgen/examples/ex_data_generator_eval.sh` 与 `aha/evaluation/eval_metrics/` 评测脚本路径（FailGen 数据生成、RoboPoint/Vicuna 微调命令及 ROUGE-L / LLM Fuzzy / Binary Success 评测入口）。

## 运行入口核对

- **提交及入口：** [`NVlabs/AHA@0d39c059`](https://github.com/NVlabs/AHA/tree/0d39c0591566ddaf997be5822f3dead8e08501aa) · [`README.md`](https://github.com/NVlabs/AHA/blob/0d39c0591566ddaf997be5822f3dead8e08501aa/README.md)、[`aha/Data_Generation/rlbench-failgen/examples/ex_data_generator_eval.sh`](https://github.com/NVlabs/AHA/blob/0d39c0591566ddaf997be5822f3dead8e08501aa/aha/Data_Generation/rlbench-failgen/examples/ex_data_generator_eval.sh)、[`aha/evaluation/eval_metrics/LLM_fuzzy.py`](https://github.com/NVlabs/AHA/blob/0d39c0591566ddaf997be5822f3dead8e08501aa/aha/evaluation/eval_metrics/LLM_fuzzy.py)
- **核对结果：** 仓库包含 `aha/Data_Generation/rlbench-failgen`（基于 PyRep/CoppeliaSim 的 `ex_custom_data_generator.py` 与 `make_json.py` 生成失败样本）、基于 `RoboPoint/scripts/finetune_vicuna.sh` 的微调指引，以及 `aha/evaluation/eval_metrics/`（`LLM_fuzzy.py`、`check_answer_ROGUE.py`、`check_answer_Yes_No.py`）三项评测脚本。
- **对应条目：** [AHA](../../wiki/entities/paper-agentic-2410-00371.md)
