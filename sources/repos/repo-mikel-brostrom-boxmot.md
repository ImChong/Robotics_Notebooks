# mikel-brostrom/boxmot：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/mikel-brostrom/boxmot
- **入库日期：** 2026-12-10
- **核对范围：** 在提交 `8351f5c7` 核对 `README.md`、`LICENSE`、`pyproject.toml`、`boxmot/configs/runtime.yaml`、`boxmot/engine/cli.py`、`boxmot/engine/service/app.py` 与 `boxmot/engine/streaming/runtime.py`
- **通读：** 已完成
- **核对的提交：** `8351f5c74d5dda49cd1b322664f5cd42230cdb6a`
- **README：** https://github.com/mikel-brostrom/boxmot/blob/8351f5c74d5dda49cd1b322664f5cd42230cdb6a/README.md
- **维护方短描述：** BoxMOT: Pluggable multi-object tracking in Python and C++ for axis-aligned and oriented boxes, now with Helm deployment for continuous camer…
- **文档段落：** 入门指引、评测说明
- **核对结论：** 该仓库（包版本 `26.0.0`，采用 AGPL-3.0 协议）是一个同时支持 Python 与可选原生 C++ 后端（`--tracker-backend cpp`）的可插拔多目标跟踪（MOT）框架，统一支持轴对齐边界框（AABB）与旋转框（OBB）检测输入（涵盖 OccluBoost、BoT-SORT、BoostTrack、StrongSORT、DeepOCSORT、ByteTrack、HybridSORT、OC-SORT、SF-SORT 等）。工程架构由三部分入口构成：1）懒加载 Click CLI `boxmot`（`boxmot/engine/cli.py`），集成 `track`、`materialize`、`eval`、`tune`、`research`、`train-reid`/`eval-reid`/`compare-reid`、`export`、`build` 与持续流式监控 `stream`；2）FastAPI 无检测器有状态跟踪微服务 `boxmot-service`（`boxmot/engine/service/app.py`）；3）Python 库接口（如 `OccluBoost(is_obb=...)`）。项目要求 Python `>=3.10,<3.14`，固定 `opencv-python==4.11.0.86` 与 `numpy>=2.2.0`，且在启用 VLM 人物属性增强和 Helm 连续监控流时需依赖 PostgreSQL（租约与事件日志）及 Ollama/vLLM 服务。
- [README.md](https://github.com/mikel-brostrom/boxmot/blob/8351f5c74d5dda49cd1b322664f5cd42230cdb6a/README.md)
- [pyproject.toml](https://github.com/mikel-brostrom/boxmot/blob/8351f5c74d5dda49cd1b322664f5cd42230cdb6a/pyproject.toml)
- [boxmot/engine/cli.py](https://github.com/mikel-brostrom/boxmot/blob/8351f5c74d5dda49cd1b322664f5cd42230cdb6a/boxmot/engine/cli.py)
- [boxmot/engine/service/app.py](https://github.com/mikel-brostrom/boxmot/blob/8351f5c74d5dda49cd1b322664f5cd42230cdb6a/boxmot/engine/service/app.py)
