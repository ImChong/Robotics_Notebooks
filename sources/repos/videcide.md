# ViDecide 代码、模型与数据核验

- **类型：** repo
- **代码：** [Kevin-thu/ViDecide](https://github.com/Kevin-thu/ViDecide)
- **论文：** [arXiv:2611.26389](https://arxiv.org/abs/2611.26389) · [归档](../papers/videcide_arxiv_2611_26389.md)
- **项目页：** [官网](https://kevin-thu.github.io/ViDecide/) · [归档](../sites/videcide.md)
- **权重：** [模型卡](https://huggingface.co/Kevin-thu/ViDecide)；[文件树](https://huggingface.co/Kevin-thu/ViDecide/tree/main)
- **数据：** [数据卡](https://huggingface.co/datasets/Kevin-thu/ViDecide-Data)；[文件树](https://huggingface.co/datasets/Kevin-thu/ViDecide-Data/tree/main)
- **许可：** S-Lab License 1.0 非商业用途，继承 Causal-Forcing / Wan 的 overlay 为 Apache-2.0，部分 RoboTwin 文件 MIT；模型数据 CC BY-NC 4.0，DINOv3 权重需单独申请并遵守其许可。不能把发布称作无商用限制的开源。
- **核读范围：** 2026-12-31 下载公开源码，树 SHA `d677a72151781ace9c63f83e2ddbf8ca21b8f519`；README/LICENSE/NOTICE、demo.py、RolloutEngine、video_parser、eval_causal、RoboTwin verifier/state reader/appearance 入口、posttrain prepare/train、CFT配置和 CPU 测试；核读两个 HF 卡全文。GPU 训练及模型推理未运行，第三方权重/视频归档未全量下载。
- **通读：** 已完成

## 代码入口与关键语义

- `demo.py --verify` 仅在 CPU 读视频并调用 `summarize → parse_video`；模型生成入口 `demo.py --model` 读取帧与提示、加载带配置的 checkpoint、Wan wrapper/text encoder/VAE；`RolloutEngine.run_batch` 为清洁历史填 KV cache、调用 `denoise_latent` 的调度器，在增量 VAE 解码后检查 EOS；`stop_on="eos"` 或 latent cap。实际代码按检查间隔/段边界检查，输出裁到320帧；不是要求每个新像素帧立即触发独立推理。
- `src/videcide/tasks/video_parser.py::find_eos_frame`：10像素等比例边带，接近目标色或满足红占优阈值，达到70%即识别第一个 EOS；`parse_video` 保留 EOS 前/含边框帧做规则核验，并回传 `task_success` 与 `eos_detected`。重要代码边界：FlowFree 成功判据是规则合法且全格填满，不强制 EOS；Maze/Sokoban 要求 EOS。不要把所有 SSR 直接解释成自停准确率。
- `scripts/eval/eval_causal.py` 使用相同 rollout engine；三个游戏当场判分，VBVR 和 RoboTwin 先生成视频再独立评分。RoboTwin `scripts/robotwin/verifier.py → state_reader.infer/state_checker.check/local_quality_binary`，冻结 DINOv3 验块状态及局部外观，DINOv2 特征库用于后训练采样，不是最终评测外观头。
- `scripts/posttrain/collect_<benchmark>.py` 采样根视频和分支；prepare 脚本校验前缀、成功续段、分歧位置与失败噪声重构。Sokoban 的 `prepare_sokoban_cft.py::noise_main` 从记录 seed 重建失败 trajectory d 对应 noise；`NativeRFTModel.generator_loss` 替换 fork noise；`collected_rft_mask` 对 fork 和其余有效后缀各分配一半权重（存在后缀才拆分），validity mask 不监督共享前缀；`NativeRFTTrainer.train_one_step` 以 0.5 概率 fork sigma=1，混入专家行。公开脚本支持 continued SFT、sample/decision RFT；README 未列 Flow-GRPO、DiffusionNFT 可直接运行的发布路径，不宣称完整复现全部对照。
- Causal-Forcing 固定提交 `3e7cc998e745afd439d5b691e30b8a4a5d48ce38` 加 overlay；RoboTwin 固定提交 `ea8b21121ebb3cd201ff5b3fe361944ac94eda3f`。官方环境 Python3.10/CUDA12.6/PyTorch2.6，生成单条约30GB GPU 显存，batch8约72GB；两GPU SFT每卡峰65GB、CFT80GB，普通8GB显卡不具备官方完整推理条件。

## 资源与测试

- HF 模型 revision `b4e4aee69d39764170fdb156f76d03db9187175c`，公开 ungated 40,781,971,385 Byte 仓库存储（含4个 CFT 模型及机器人 verifier）。模型目录各 config 和 BF16 safetensors；还需要独立 Wan2.2 text encoder/VAE 及门控 DINOv3。非 DiT-B 权重全集。
- HF 数据 revision `46d4cdf552be1616994f7c9447b86c86e785acb4`，公开 ungated 7,689,276,000 Byte 存储，卡片称86,400视频和200,626解压文件。实际下载 RoboTwin-Plan/test.jsonl：700行、700唯一ID、每行有 seed_offset；子任务计数100/300/50/50/100/100与表S1一致，SHA256 `1fa06170ee5ba00a87ff360c69fe6a9d215a9a13b5fae135c01c305cc97e30e4`。未下载所有视频，不宣称完整数据集审计。
- CPU 原作者 `tests/test_configs.py tests/test_verifiers.py` 共58通过、4跳过（缺完整基准数据），未运行依赖 torch 的 test_seeds.py。测试涵盖配置解析、规则可接受专家视频、删除 EOS/早停/非法转移等破坏案例；不是模型精度或真机验证。另以原作者内置两题的 render_optimal 生成 MP4，再走实际 `demo.py --verify`，FlowFree、Sokoban 均严格成功、169帧、EOS165（10.31s）。去除 EOS 后 FlowFree 仍返回 success=true，Sokoban=false，两条实验确认源码的自停判据差异。

- [ViDecide 详情](../../wiki/entities/paper-videcide.md)
