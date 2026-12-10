# ShaoanWang/TrackVLA：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/ShaoanWang/TrackVLA
- **入库日期：** 2026-12-10
- **核对范围：** 在提交 `c69f9d98a73c8c9d16c7cf49351354c32d8bc0cd` 下通读 `README.md`、`habitat-lab/setup.py`、`eval_baseline.sh`、`eval_uninavid.sh`、`run.py`、`agent_uninavid.py`、`baseline_agent.py`、`analyze_results.py`、`download_humanoid_data.py`、`evt_bench/__init__.py`、`evt_bench/additional_action.py` 与 `evt_bench/additional_metric.py`。
- **通读：** 已完成
- **收录时入口：** https://github.com/wsakobe/TrackVLA（当前 GitHub 指向上述仓库）
- **核对的提交：** `c69f9d98a73c8c9d16c7cf49351354c32d8bc0cd`
- **README：** https://github.com/ShaoanWang/TrackVLA/blob/c69f9d98a73c8c9d16c7cf49351354c32d8bc0cd/README.md
- **维护方短描述：** \[CoRL 2025\] Repository relating to "TrackVLA: Embodied Visual Tracking in the Wild"
- **核对结论：** 该仓库对应 CoRL 2025 论文《TrackVLA: Embodied Visual Tracking in the Wild》（arXiv:2505.23189），当前以基于 `habitat-sim==0.3.1` 与定制版 `habitat-lab` 构建的 EVT-Bench 具身视觉跟踪评测基准和推理入口为主。`run.py` 通过 `run_exp` 调度 `uni-navid`（`agent_uninavid.py` 中的 `UniNaVid_Agent`，需外部加载 Uni-NaVid 模型）与基线 `baseline`（`baseline_agent.py` 中的 `GTBBoxAgent`），并将 `run_type == "train"` 显式标记为 `ValueError("Not supported now")`。仓库根目录无 `LICENSE` 文件（GitHub API 为空），README 声明采用 CC BY-NC-SA 4.0（非商业共享），而内置子目录 `habitat-lab/setup.py` 声明为 MIT 许可。

## 已核对的关键上游文件

- [run.py](https://github.com/ShaoanWang/TrackVLA/blob/c69f9d98a73c8c9d16c7cf49351354c32d8bc0cd/run.py)
- [agent_uninavid.py](https://github.com/ShaoanWang/TrackVLA/blob/c69f9d98a73c8c9d16c7cf49351354c32d8bc0cd/agent_uninavid.py)
- [evt_bench/additional_action.py](https://github.com/ShaoanWang/TrackVLA/blob/c69f9d98a73c8c9d16c7cf49351354c32d8bc0cd/evt_bench/additional_action.py)
- [evt_bench/additional_metric.py](https://github.com/ShaoanWang/TrackVLA/blob/c69f9d98a73c8c9d16c7cf49351354c32d8bc0cd/evt_bench/additional_metric.py)
