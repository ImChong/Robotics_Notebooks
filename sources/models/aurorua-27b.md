# AuroRUA-27B 官方模型卡

- **模型：** https://huggingface.co/ruili3/AuroRUA-27B
- **版本：** [eef9d4aef6176b53d461612766b35ac41a2c1707](https://huggingface.co/ruili3/AuroRUA-27B/tree/eef9d4aef6176b53d461612766b35ac41a2c1707)
- **论文：** https://arxiv.org/abs/2612.31345
- **项目主页：** https://auro-rua.github.io/
- **代码：** https://github.com/ruili3/auro-rua
- **核对日期：** 2026-12-24
- **核对范围：** 完整模型卡（方法、工具列表、vLLM 与 API 示例、许可）和 Hugging Face API 文件清单；未下载权重。
- **通读：** 已完成

- Apache-2.0，基座 Qwen/Qwen3.8-27B；API 标记 gated=false、private=false，权重为 model-00001-of-00002.safetensors、model-00002-of-00002.safetensors，附 index、tokenizer、chat template、processor/config 等文件。
- 模型卡测试于 80GB GPU；vLLM BF16、98,304 最大长度、Qwen XML tool parser、至多 64 图、prefix cache；模型调用工具所需其他权重未随包发布。27B BF16 参数内存粗估约 54GB（十进制），并非显存运行时实测，不能直接推断消费卡可运行。
- 单轮读任务、工具回执、RGB-D 图像或查询结果，输出理由和工具调用。实际执行环境与工具需另接官方 harness，不能将模型卡示例作为机器人部署程序。

- [源码归档](../repos/auro-rua.md)
- [详情节点](../../wiki/entities/paper-aurorua.md)
