# AlphaBrainGroup/AlphaBrain2_0_RoboCasa365

> 来源归档（repo / 官方评测推理释放）

- **标题：** AlphaBrain2.0 — RoboCasa365 Evaluation Release
- **类型：** repo
- **来源：** 智平方 AI² Robotics XLab（GitHub: `AlphaBrainGroup`）
- **链接：** <https://github.com/AlphaBrainGroup/AlphaBrain2_0_RoboCasa365>
- **钉定提交：** `ed90710053`（2026-12-24T07:20:49Z，`Initial release: AlphaBrain2.0 RoboCasa365 inference code`；仓创建于 2026-12-23T11:27:38Z）
- **许可：** 根 `LICENSE` 为 **MIT License**（另附 rebase 归因与保留上游至少两条最新提交的附加条款，故 GitHub SPDX 自动识别为 `NOASSERTION`）。部分源文件头部保留 `starVLA` / `QwenPI_v3` MIT 版权声明。
- **权重引用：** `scripts/download_ckpt.sh` 默认拉取 Hugging Face [`AlphaBrain2/AlphaBrain2_0_RoboCasa365`](https://huggingface.co/AlphaBrain2/AlphaBrain2_0_RoboCasa365)（注：**2026-12-31 匿名 HTTP 访问返回 401 `Invalid username or password`**；`/api/models?author=AlphaBrain2` 为空；`AlphaBrain2/RoboTwin` 亦返回 401）。
- **论文/报告关联：** [AlphaBrain 2.0 技术报告归档](../papers/alphabrain-2-technical-report-202612.md)、[官方项目页归档](../sites/alphabrain-2.md)
- **入库日期：** 2026-12-31
- **一句话说明：** AlphaBrain 2.0 在 **RoboCasa365** 50 任务基准（`v1.0.1`，`split=pretrain`）上的官方 **eval-only** WebSocket 推理服务与 MuJoCo/RoboSuite 并行评测客户端实现。
- **沉淀到 wiki：** [`wiki/entities/paper-alphabrain-2.md`](../../wiki/entities/paper-alphabrain-2.md)

## 核对范围与开源边界（2026-12-31）

- **已通读 / 核查文件：** 根 `README.md`、`LICENSE`、`EVALUATION.md`、`SHA256SUMS.txt`、仓库完整文件树、`scripts/download_ckpt.sh`、`scripts/serve.sh`、`scripts/eval_smoke.sh`、`scripts/eval_50tasks.sh`、`eval_configs/protocol.json`、`eval_configs/config.inference.json`、`eval_configs/build_report.inference.json`、`eval_configs/rollout_config.json`、`code/SOURCE_FILES.json`、`code/serve_release.py`、`code/deployment/model_server/server_policy.py`、`code/deployment/model_server/tools/websocket_policy_server.py`、`code/deployment/model_server/tools/websocket_policy_client.py`、`code/deployment/model_server/tools/batch_executor.py`、`code/scripts/v2/infer/batch_policy.py`（入口与主流程）、`code/scripts/v2/infer/loading.py`（函数索引）、`code/scripts/v2/eval/rollout/__main__.py`、`run.py`、`worker.py`、`code/scripts/v2/eval/benchmarks/robocasa.py`、`robocasa_runtime.py`（函数索引）、`observation_history.py`、`code/alphamodel/model/framework/alphavla.py`（文档与导入）、`code/alphamodel/model/modules/memory/ttt.py` 与 `write_rules/gd.py`（文档与接口）。
- **开源结论：部分开源（仅 RoboCasa365 eval-only 推理与评测代码）**
  - **已公开：** WebSocket 策略服务端、V2 批推理与 `AlphaVLA` 模型前向/记忆/Harness 模块源码、RoboCasa365 50 任务评测配置与并行 rollout 器。
  - **未公开 / 受限：** 无训练代码、无数据处理管线（AlphaData / AlphaLabel）源码、无 RoboTwin / RoboDojo / AlphaBot 2 发布、无 SNN / 脊髓反射源码；脚本指向的 HF 权重 `AlphaBrain2/AlphaBrain2_0_RoboCasa365` 匿名访问 **401**（未完成权重下载与 SHA256 校验）。
- **未执行验证：** 未安装 CUDA / FlashAttention-2 / MuJoCo EGL 环境，未运行策略服务端或仿真评测。

## 官方运行入口与目录结构

| 路径 | 作用 |
|---|---|
| `scripts/download_ckpt.sh` | 通过 `huggingface_hub.snapshot_download` 拉取 `AlphaBrain2/AlphaBrain2_0_RoboCasa365` |
| `scripts/serve.sh` → `code/serve_release.py` | 封装单卡显存采样与 `deployment.model_server.server_policy`，启动 `WebsocketPolicyServer` |
| `scripts/eval_smoke.sh` / `scripts/eval_50tasks.sh` | 准备 `rollout_config.json`，启动 `python -m scripts.v2.eval.rollout` 与 `scripts/summarize_results.py` |
| `code/scripts/v2/infer/batch_policy.py` | `BatchPolicy`：会话管理、观测预处理、记忆读写/WarmPrior 分支、去噪采样与反归一化 |
| `code/scripts/v2/eval/rollout/run.py` / `worker.py` | `forkserver` 多进程可断点续跑调度器；每个 worker 绑定一个 `robocasa.Environment` 与 `WebsocketClientPolicy` |
| `code/alphamodel/model/framework/alphavla.py` | 主模型（标注承袭 `starVLA` `QwenPI_v3` 结构）：Qwen3-VL-4B + `LayerwiseProjector` + `LayerwiseFlowMatchingHead` |
| `code/alphamodel/model/modules/memory/ttt.py` / `write_rules/gd.py` | 可切换 TTT-MLP 快权重记忆实现（源码注释指明公式对齐 JAX `ttt_robottt.py`） |

## 实测配置与技术报告差异（关键核验）

| 配置项 | 技术报告通用描述 | RoboCasa365 发布配置（`eval_configs/`） |
|---|---|---|
| `action_horizon` / `execution_steps` | `50` / **`16`**（30 Hz 约 0.533 s） | `50` / **`15`**（`replan_steps: 15`, `execution_horizon: 15`） |
| `memory.enabled` | Stage 2 启用 SynapMem 快权重 | **`false`**（改用 `observation_history.mode: "sparse12"`，含初始帧 + `relative_steps: [-6, -4, -2, 0]`，`multiscale_video` `256` / `[256, 384]`） |
| `harness.mode` / `icl.enabled` / `sensors.enabled` | 支持多模态 Harness 提示与传感器 | 全部为 **`null` / `false`** |
| `denoising_steps` | 常规 10 Euler 步（RoboTwin 20 步） | `10`（`num_inference_steps: 10`） |
| `camera_order` | 最多三视图 256×256 | `["left", "right", "wrist"]`（`frame_flag: true`, `camera_pe: true`, `dims: 32`） |

## README 报告结果（5-seed mean，未独立复跑）

- Overall（50 任务）：**64.67%**
- Atomic-Seen（18 任务）：**82.48%**
- Composite-Seen（16 任务）：**61.33%**
- Composite-Unseen（16 任务）：**47.96%**
- 加权核对：`(82.48×18 + 61.33×16 + 47.96×16) / 50 = 64.668% ≈ 64.67%`。

## 相关归档

- [AlphaBrain 2.0 技术报告](../papers/alphabrain-2-technical-report-202612.md)
- [AlphaBrain 2.0 官方项目页](../sites/alphabrain-2.md)
- [机器人前瞻报道核验](../blogs/wechat_robotics_forward_alphabrain2_2026-12-31.md)
- [既有 AlphaBrain（NeuroVLA）仓库](../repos/alphabrain.md)（独立旧代框架，勿混同）
