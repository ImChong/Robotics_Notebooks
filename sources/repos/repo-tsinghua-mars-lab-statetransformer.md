# Tsinghua-MARS-Lab/StateTransformer：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/Tsinghua-MARS-Lab/StateTransformer
- **入库日期：** 2026-12-10
- **核对范围：** 在提交 `b82f9bcf5c9056d0fc5afe9da3350d9bd1c5a9c5` 下通读 `README.md`、`setup.py`、`requirements.txt`、`Dockerfile`、`run.sh`、`runner.py`、`run_nuplan_simulation.py`、`nuplan_simulation/planner.py`、`nuplan_simulation/planner_utils.py`、`nuplan_simulation/train150k_split.yaml` 与 `transformer4planning/models/backbone/str_base.py`。
- **通读：** 已完成
- **核对的提交：** `b82f9bcf5c9056d0fc5afe9da3350d9bd1c5a9c5`
- **README：** https://github.com/Tsinghua-MARS-Lab/StateTransformer/blob/b82f9bcf5c9056d0fc5afe9da3350d9bd1c5a9c5/README.md
- **文档段落：** 入门指引、数据入口说明
- **核对结论：** 该仓库实现论文 StateTransformer-2（STR2，arXiv:2410.15774），包名为 `transformer4planning`（v1.0.0），采用 ViT 栅格环境编码器与因果 Mixture-of-Experts（MoE）Transformer 主干进行自回归自动驾驶运动规划，并在 `STR` 类中联合支持提议轨迹、关键点扩散解码（`KeyPointDiffusionDecoder`）与轨迹预测损失。训练主入口为 `runner.py`（结合 `run.sh` 通过 `torchrun` / `torch.distributed.run` 启动并加载 Hugging Face Arrow 缓存数据集），闭环评测由 `run_nuplan_simulation.py` / `run_simulation_closed.py` 调用 NuPlan `Planner(AbstractPlanner)` 完成。GitHub 元数据未检测到根目录 `LICENSE` 文件，但 `setup.py` 中声明 `license="MIT"`；同时 README 明确指出其中提及的 Li-Auto 私有数据集不对外公开，仅提供 NuPlan 数据预处理流程与链接。

## 已核对的关键上游文件

- [runner.py](https://github.com/Tsinghua-MARS-Lab/StateTransformer/blob/b82f9bcf5c9056d0fc5afe9da3350d9bd1c5a9c5/runner.py)
- [transformer4planning/models/backbone/str_base.py](https://github.com/Tsinghua-MARS-Lab/StateTransformer/blob/b82f9bcf5c9056d0fc5afe9da3350d9bd1c5a9c5/transformer4planning/models/backbone/str_base.py)
- [run_nuplan_simulation.py](https://github.com/Tsinghua-MARS-Lab/StateTransformer/blob/b82f9bcf5c9056d0fc5afe9da3350d9bd1c5a9c5/run_nuplan_simulation.py)
- [nuplan_simulation/planner.py](https://github.com/Tsinghua-MARS-Lab/StateTransformer/blob/b82f9bcf5c9056d0fc5afe9da3350d9bd1c5a9c5/nuplan_simulation/planner.py)
