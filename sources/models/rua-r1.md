# RUA-R1 模型发布记录

- **模型：** [Stage 2](https://huggingface.co/RLinf/RUA-R1) · [Stage 1](https://huggingface.co/RLinf/RUA-R1-Stage1)；基座 Qwen/Qwen3.8-27B。
- **版本：** Stage 2 [548cc2dd464b201e5e03c6146ad4d46caf6d2112](https://huggingface.co/RLinf/RUA-R1/tree/548cc2dd464b201e5e03c6146ad4d46caf6d2112)
- **论文：** https://arxiv.org/abs/2612.41437v1
- **项目主页：** https://rua-r1.github.io/
- **代码：** https://github.com/RLinf/RLinf/tree/reproduce/rua-r1
- **核对日期：** 2026-12-27
- **核对范围：** Stage 2 完整模型卡与 API 元数据、权重文件清单、Stage 1 公共链接；未下载权重。
- **通读：** 已完成

- 公共 ungated、非 private，Apache-2.0 模型卡声明，18 个 safetensors 权重分片，API 给出 BF16 27,356,728,560 参数，总权重 54,713,721,612 字节（约 50.96 GiB），不能视为运行所需显存，另需 KV cache、视觉与 SAM 3 等服务。
- 推荐服务参数 `temperature=0.6`、128k 上下文、100 轮、K=4；框架 SGLang 或 vLLM，机器人控制仍需原生 Harness。HF 模型卡论文链接仍是占位，原文以 arXiv 真实 v1 链接为准；模型卡对 PyRUA-Coder 的 RL 更新数与论文不同，详见论文归档。
- [论文](../papers/rua-r1-arxiv-2612-41437.md) · [源码](../repos/rua-r1-reproduction.md) · [详情](../../wiki/entities/paper-rua-r1.md)
