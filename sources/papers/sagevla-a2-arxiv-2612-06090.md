# SageVLA-A2: Zero-Shot Instruction Following with Unified Autoregressive Reasoning

- **类型：** paper
- **论文：** [摘要](https://arxiv.org/abs/2612.06090v1) · [PDF](https://arxiv.org/pdf/2612.06090v1) · [HTML](https://arxiv.org/html/2612.06090v1)
- **版本：** v1，2026-12-03。
- **机构：** 上海人工智能实验室 Physical Intelligence Team。
- **项目页：** <https://sage-physicalai.github.io/sagevla-a2/>
- **代码：** <https://github.com/Sage-PhysicalAI/SageVLA-A-series>
- **核对范围：** v1 正文 §1–6、数据表 1–2、图 8–14、表 3–6 及 Contributors；对照项目实机入口、三种推理和模型集合。
- **通读：** 已完成
- **对应节点：** [SageVLA-A2：基于统一自回归推理的零样本指令跟随](../../wiki/entities/paper-sagevla-a2.md)

SageVLA-A2 用一个自回归视觉语言主干联合建模视觉历史、文本推理、未来图像和离散动作，并用轻量 flow-matching 专家生成连续动作。

[官方 README](https://github.com/Sage-PhysicalAI/SageVLA-A-series) 标注 CC BY-NC-SA 4.0，并提供 [模型集合](https://huggingface.co/collections/InternRobotics/sagevla-a2)、开环检查、[ARX 实机推理入口](https://github.com/Sage-PhysicalAI/SageVLA-A-series/blob/3a6b7a46aa479dd0b6a3af6a59ada366b3e34dd8/deploy/infer_sagevla_a2.py) 及 RoboTwin 脚本。其他若干基准与专项微调脚本仍为待发布。已静态读实机推理实现，无下载权重或执行。

[官方项目归档](../sites/sagevla-a2.md)
