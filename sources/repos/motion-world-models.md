# MWMs 官方复现代码

- **论文：** https://arxiv.org/abs/2612.41448v1
- **项目主页：** https://lostxine.github.io/MWMs/
- **代码：** https://github.com/LostXine/MWMs
- **固定源码：** [820be228717870679570679ef6ec2749b6398655](https://github.com/LostXine/MWMs/tree/820be228717870679570679ef6ec2749b6398655)
- **权重：** https://huggingface.co/variante/MWMs-CALVIN
- **核对日期：** 2026-12-27
- **核对范围：** README 完整流程、CALVIN `05_evaluate_policy.sh`、`policy/evaluate.py`、`agent.py`、`backbone.py`、`head.py` 实际入口与调用、评测 YAML。未下载模型或 CALVIN 仿真数据、未运行 GPU 测试。
- **通读：** 已完成相关运行路径的源码核对，未逐文件审计全部依赖。

| 入口 | 实际功能 |
| --- | --- |
| `scripts/calvin/00_prepare_data.py` | CALVIN 原始数据转换成训练 H5（RGB、RAFT 光流、相对深度、动作、状态） |
| `01_text_cache.sh` / `02_train.sh` / `04_train_policy.sh` | 文本 cache、Motion Dreamer stage 1、Action Expert 与 LoRA stage 2；`03_generate.sh` 是可选视频诊断 |
| `scripts/calvin/05_evaluate_policy.sh` | 按 GPU/SHARDS_PER_GPU 并行调用 `python -m mwm.policy.evaluate`，所有 shard 成功才调用 aggregate 产生 summary.json |
| `mwm/policy/evaluate.py` | `PolicyAgent` 初始化，按子任务 `reset`；循环执行 `agent.step(obs, instruction)` → `env.step(action)`，记录轨迹并评测 |
| `mwm/policy/agent.py` | `step` 队列空时 `plan`，plan 只读 `rgb_obs` / `robot_obs` 及缓存文本，生成静态/腕部 RGB 网格；`_predict` 先 VAE encode，随后 backbone，一次 head.predict；截取 12 步入队，逐步弹出并夹爪二值化 |
| `mwm/policy/backbone.py` | `WanFeatures.forward` 首帧 latent + 固定未来噪声，在最后 block 取 5×96×3072 特征，不执行视频解码 |
| `mwm/policy/head.py` | `ActionHead.predict` 计算每动作维 logits，argmax 查找 bin center，clip 到 [-1,1] |
| `mwm/policy/latency.py` | 支持 separate eager / CUDA graph 计时；公开 README 说明必须核验全部 17 预测动作与原始 eager policy parity |

许可证 MIT，基础 Wan 许可独立；论文实际发布范围 CALVIN。README 本地流程要求 CUDA PyTorch、CALVIN repo/依赖、Wan 模型和文本 cache；GPU memory 约 11–12 GB 每闭环 shard，预训练 stage1 全局规模不同。源码当前没有作者真机训练数据、策略 checkpoint 和部署 SDK。实际读取 `docs/evaluation_integrity.md`：`run.json` 记录 checkpoint、base weights、文本 contexts、模拟器配置与任务序列/执行参数，缺失或冲突结果默认拒绝 aggregate；显式 `--allow_partial` 才允许不完整报告。小型 CPU fixture 从固定源码 AST 提取 `PolicyAgent.step/reset` 原函数（假 plan 返回 17 步），连续调用 13 次确认仅 2 次 plan、前 12 步逐步执行、夹爪二值 ±1、reset 清空队列；未执行真实 DiT、CUDA 或仿真。详情及论文对照见 [实体](../../wiki/entities/paper-motion-world-models.md) · [项目页](../sites/motion-world-models.md) · [论文](../papers/motion-world-models-arxiv-2612-41448.md) · [模型](../models/motion-world-models-calvin.md)。
