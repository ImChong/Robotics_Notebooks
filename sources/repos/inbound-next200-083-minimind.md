# MiniMind｜固定一手资料核对

- **类型：** repos
- **一手原文：** <https://github.com/jingyaogong/minimind/blob/96de8920ad12d888fb5c1c8ab4a42065f4c2ed98/README.md>
- **核对范围：** 固定中文 README 的训练数据清单、原生预训练/微调/对齐入口、模型预算与 Apache-2.0 声明。
- **核对日期：** 2026-12-12
- **通读：** 已完成

## 核对要点

MiniMind 的预训练、全参数 SFT 与评估示例分别加载不同数据文件及 checkpoint；README 的 agent_rl.jsonl 是多轮工具训练语料，和主线文本 SFT 数据用途不同。

## 工程应用与适用边界

以一个版本的 tokenizer、模型配置、数据选择和 checkpoint 做可再现实验；把训练预算、可复制脚本与权重大小分开说明。

这是语言模型训练项目，不说明机器人动作能力。不同来源数据仍适用各自许可，代码 Apache-2.0 不为数据授权。
