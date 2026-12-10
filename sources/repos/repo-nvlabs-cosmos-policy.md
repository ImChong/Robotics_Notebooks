# NVlabs/cosmos-policy：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/NVlabs/cosmos-policy
- **入库日期：** 2026-12-10
- **核对范围：** 上游仓主页、`README.md`、`LIBERO.md`、`ROBOCASA.md`、`ALOHA.md`、`SETUP.md`、`pyproject.toml`、`cosmos_policy/pyproject.toml`、`cosmos_policy/experiments/robot/cosmos_utils.py`、`cosmos_policy/experiments/robot/libero/run_libero_eval.py`、`cosmos_policy/experiments/robot/aloha/deploy.py`（pinned commit `18a2accadf4e7a3531e56754102af5a24d2316da`）。
- **通读：** 已完成
- **核对的提交：** `18a2accadf4e7a3531e56754102af5a24d2316da`
- **README：** https://github.com/NVlabs/cosmos-policy/blob/18a2accadf4e7a3531e56754102af5a24d2316da/README.md
- **维护方短描述：** Cosmos Policy
- **文档段落：** 入门指引、训练说明、引用信息
- **核对结论：** 该仓库为论文 *Cosmos Policy: Fine-Tuning Video Models for Visuomotor Control and Planning*（`arXiv:2601.16163`）的官方 Apache-2.0 实现，基于 NVIDIA Cosmos-Predict2-2B 视频扩散模型微调单模型同时生成动作块、未来状态（本体与多视角图像潜变量）及状态价值用于 Best-of-N 规划。训练入口为 `cosmos_policy/scripts/train.py`（使用 `cosmos_policy/config/config.py` 配置），评测与部署入口涵盖 `run_libero_eval.py`、`run_robocasa_eval.py` 与 ALOHA 的 FastAPI 服务端 `aloha/deploy.py`（`POST /act`）。仓库包含两套 `pyproject.toml`（根目录 `1.0.0` 与 `cosmos_policy/` 子包 `0.1.0`），通过 `uv` 互斥依赖组（`libero`、`robocasa`、`aloha`）管理不同基准与 CUDA 12.8 环境，且推理与训练需预先下载 Hugging Face 检查点、数据集统计量 `.json` 及预计算 T5 文本嵌入 `.pkl`。
- [README.md](https://github.com/NVlabs/cosmos-policy/blob/18a2accadf4e7a3531e56754102af5a24d2316da/README.md)
- [LIBERO.md](https://github.com/NVlabs/cosmos-policy/blob/18a2accadf4e7a3531e56754102af5a24d2316da/LIBERO.md)
- [cosmos_policy/experiments/robot/libero/run_libero_eval.py](https://github.com/NVlabs/cosmos-policy/blob/18a2accadf4e7a3531e56754102af5a24d2316da/cosmos_policy/experiments/robot/libero/run_libero_eval.py)
- [cosmos_policy/experiments/robot/aloha/deploy.py](https://github.com/NVlabs/cosmos-policy/blob/18a2accadf4e7a3531e56754102af5a24d2316da/cosmos_policy/experiments/robot/aloha/deploy.py)
