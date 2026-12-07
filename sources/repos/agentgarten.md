# AgentGarten 官方仓库

> 来源归档（repo）

- **标题：** AgentGarten: Code Worlds for Evolving Agents
- **类型：** repo
- **链接：** <https://github.com/MirroS-Lab/AgentGarten>
- **论文：** <https://arxiv.org/abs/2610.12374>
- **项目页：** <https://mirros-lab.github.io/agent-garten/>
- **许可证：** Apache-2.0（README / `pyproject.toml`）
- **核查提交：** [a18eec8a08553e6788e14844a265677074e52114](https://github.com/MirroS-Lab/AgentGarten/tree/a18eec8a08553e6788e14844a265677074e52114)
- **入库日期：** 2026-10-12
- **一句话说明：** 已开放 Cosmos3-Nano 几何条件神经渲染器的训练配方、checkpoint 和块式流式推理；完整 code-world 环境与 practice/playbook loop 尚未发布。
- **沉淀到 wiki：** [`wiki/entities/paper-agentgarten.md`](../../wiki/entities/paper-agentgarten.md)

## 开源边界（README，核查日 2026-12-07）

| 状态 | 内容 |
|---|---|
| **已开源** | `wm/` neural renderer 训练与推理；`scripts/run.sh` 训练入口；`Cosmos3Stream` 块式流推理；`prepare_serving` 手写 kernel / CUDA Graph serving；HF renderer checkpoint |
| **待发布** | streaming server / interactive frontend；code worlds 与 agents 的 rounds-of-play / review / playbooks practice loop |
| **运行要求** | Python 3.11+、PyTorch 2.9+、CUDA；按 README 安装 `pip install -e '.[data,media,wandb,te]'`，另下载 Cosmos3-Nano 与 Wan 2.2 VAE 权重 |

## README 中的渲染推理骨架

1. `inspect_artifact` / `load_artifact` 载入 student renderer。
2. `wm/inference/serving.py:prepare_serving` 包装推理层；首次调用才触发 kernels 编译与图捕获。
3. `Cosmos3Stream.start` 用 clean first-frame latent 和首块条件启动。
4. 调用方按 `RCM_ENDPOINTS` 推进，`streaming.py:denoise` 只读历史 KV 并返回速度，调用方再算 clean latent；`commit` 重编码 clean block，发布与裁剪缓存。
5. 调用方把 clean latent 交给解码器输出 RGB；历史 KV 不直接作为像素解码输入。

[HF 模型卡](https://huggingface.co/MirroS-Lab/AgentGarten-renderer) 的权重许可为 OpenMDW 1.1，与仓库代码的 Apache-2.0 不同。

首次使用会发生 kernel JIT 与 graph capture，应先 warm shapes。此代码覆盖 renderer，不等同于论文完整的 agent/world runtime。

## 交叉来源

- [`wiki/entities/paper-agentgarten.md`](../../wiki/entities/paper-agentgarten.md)
- [`sources/papers/agentgarten_arxiv_2610_12374.md`](../papers/agentgarten_arxiv_2610_12374.md)
- [`sources/sites/agentgarten-project.md`](../sites/agentgarten-project.md)
- [`sources/blogs/mirros-agentgarten.md`](../blogs/mirros-agentgarten.md)
