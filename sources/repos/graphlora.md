# GraphLoRA（LLMRec）官方代码仓库

- **仓库：** <https://github.com/wgj15965/GraphLoRA>
- **核对提交：** `284147d`（`main` 分支，2026-06-23；仓库创建于 2026-03-13）
- **论文：** <https://arxiv.org/abs/2606.07526>
- **许可证：** 未声明（GitHub API `license: null`）
- **开源状态：** **已开源（代码框架完整，不含预训练权重与处理后数据集）**；仓库基于 MiniGPT-4 与 CoLLM 改造，包含图邻接矩阵构造、MF 预训练、GraphLoRA 微调与评测入口，但需用户自行准备 Vicuna-7B 权重与 ML-1M / Amazon-Book 数据集并修改多处硬编码本地路径。
- **核对范围：** 仓库完整目录树、README、`requirements.txt`、`build_graph.py`、`train_collm_mf_din.py`、`baseline_train_mf_ood.py`（头部）、`tran_configs/collm_pretrain_mf_ood.yaml`、`tran_configs/collm_pretrain_mf_ood_amazon.yaml`、`prompts/collm_movie.txt`、`prompts/collm_amazon.txt`、`minigpt4/models/minigpt4rec_v2.py`（核心 `MyLinear` / `MiniGPT4Rec_v2` / `NGCF` / `LightGCN` / `get_subgraph` / `forward_v2` / `generate_for_samples_v2` / `from_config`）、`minigpt4/models/minigpt4rec_v2_qwen.py`（结构检查，无 GraphLoRA 修改）、`minigpt4/tasks/rec_pretrain.py`、`minigpt4/tasks/rec_base_task.py`、`minigpt4/runners/runner_base_rec.py`（`RecRunnerBase` 注册与评测入口）。未实际运行训练或评测。
- **通读：** 已完成

## 主要运行入口

1. **数据集预处理：** `dataset/ml-1m/processing_ood.ipynb`、`dataset/amazon_book/processing_ood.ipynb`（以及参考脚本 `dataset/processing_ood.py`），生成 `train_ood2.pkl`、`valid_ood2.pkl`、`test_ood2.pkl`。
2. **邻接矩阵构建：** `python build_graph.py --data_dir <DATA_DIR> --dataset <movie|book>`，调用 `minigpt4/datasets/datasets/rec_gnndataset.py` 的 `GnnDataset` 生成对称归一化二部图 `D^(-1/2) A D^(-1/2)` 并复制为 `{dataset}_graph_{train,valid,test}.npz`（脚本注明仅采用训练集 `label>0` 正边）。
3. **Stage 1（MF 预训练）：** `python baseline_train_mf_ood.py`（ML-1M）或 `python baseline_train_mf_ood_amazon.py`（Amazon-Book），产出 `.pth` 协同嵌入检查点。
4. **Stage 2（GraphLoRA 微调 / 评测）：** `python train_collm_mf_din.py --cfg-path=tran_configs/collm_pretrain_mf_ood.yaml`（设置 `run.evaluate: False` 训练、`True` 评测）。实际调度链路为 `RecPretrainTask`（继承 `RecBaseTask`）+ `RecRunnerBase`（继承 `RunnerBase`）+ `MiniGPT4Rec_v2`。

## 核对出的代码 vs 论文 / README 差异

- **注入层号说明反转：** 论文 §5.1 / 图 4 及配置文件均为 **ML-1M 第 31 层**（`collm_pretrain_mf_ood.yaml: gcn_layer: 31`）、**Amazon-Book 第 15 层**（`collm_pretrain_mf_ood_amazon.yaml: gcn_layer: 15`），但仓库 `README.md` 的 Note 写反了（称 MovieLens-1M 用 15、Amazon-Book 用 31）。
- **硬编码本地绝对路径：** `minigpt4rec_v2.py::_load_adjacency_matrix()` 硬编码 `/mnt/disk2/wgj/wgj_collm/collm-datasets/...`（未从 config 读取 `data_dir`）；两个 YAML 配置里的 `llama_model`、`ckpt`、`pretrained_path`、`output_dir` 与 `datasets.*.path` 均为作者本地路径，且 movie 配置的数据段仍挂载在 `amazon_ood:` 键下。
- **LoRA 超参硬编码与缺少 `scaling`：** `MiniGPT4Rec_v2.__init__()` 中 `LoraConfig` 硬编码 `r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], lora_dropout=0.05`（仅 `self.gcn` 读取 `lora_config.r` 作为输出维）；`MyLinear.__init__()` 同样硬编码 `r=8, lora_alpha=16, lora_dropout=0.05`；且 `MyLinear.forward()` 执行 `result += lora_output` 时**未乘 `self.scaling`**。
- **无独立 `W_neck` 与双重归一化：** 源码中没有论文 Eq. (7) 单独画出的 `W_neck` 层，而是直接将 GNN 末层 `out_dim` 设为 `lora_config.r`；此外 `forward_v2()` 在调用 `self.gcn(...)` 前硬编码 `self.gcn.eval()`（关闭 GNN dropout 但仍计算梯度），并在 `NGCF/LightGCN.forward()` 末尾已做 `F.normalize(..., dim=-1) * 0.1` 之后，又在 `forward_v2()` 中重复执行了一次相同归一化缩放（`generate_for_samples_v2()` 未重复）。
- **1-hop 子图与 3 层 GNN：** `get_subgraph()` 硬编码 `DEFAULT_HOP = 1`、`MAX_NODES = None`，只扩展一跳邻居形成子图，但 `NGCF` / `LightGCN` 内部默认仍堆叠 `num_layers=3` 层消息传递。
- **Amazon 配置文件默认 `gnn_scale: 0` 且 `freeze_rec: True`：** `tran_configs/collm_pretrain_mf_ood_amazon.yaml` 中留存的是 `freeze_rec: True, freeze_proj: True, gnn_scale: 0` 的基线/阶段调试参数，复现完整 GraphLoRA 需对照论文手工打开并设定 `gnn_scale: 0.1`。

[论文核对](../papers/graphlora_arxiv_2606_07526.md) · [站内节点](../../wiki/entities/paper-graphlora-llmrec.md)
