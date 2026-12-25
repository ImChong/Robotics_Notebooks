# Dreamer 4 · Training Agents Inside of Scalable World Models

- **作者：** Danijar Hafner、Wilson Yan（共同一作）、Timothy Lillicrap，Google DeepMind。
- **一手论文：** [arXiv:2509.24527v1](https://arxiv.org/abs/2509.24527v1)，2025-09-29，32 PDF 页。
- **作者页：** <https://danijar.com/dreamer4>；页面有 16 组互动视频和真实世界反事实生成演示，未列作者训练代码或权重（2026-12-25）。
- **核对范围：** 正文 §1–5 及结论（算法1、式1–11、图1–8、表1–3）；补充 A–I 含数据条件、20 个任务/提示顺序、逐里程碑成功率及到达时间、V3 对比及三种世界模型人机交互图。项目页文字及视频入口核对，未逐个播放视频。
- **PDF SHA-256：** `8655cce4bf12ce6210f6694f83c1a723c7acd7579214ca3ebc57c4394d0b1aeb`
- **通读：** 已完成
- **对应节点：** [现有 DreamerV4 统一详情](../../wiki/entities/paper-sa-2509-24527-dreamerv4-training-agents-inside-of-scalable-wor.md)

## 机制
先训练因果 masked tokenizer，然后训练动作可选的 shortcut forcing transformer，以 clean x-prediction 和 ramp weight 降低长视频误差；空间层和仅每4层时间层拆分、GQA 减少 cache。第二阶段插入单向可见 task/agent tokens，训练 MTP policy/reward head；第三阶段冻结 backbone、保留行为先验，使用 PMPO（优势符号而非幅值）对想象轨迹训练策略与 value head。

## 量化与条件
Minecraft VPT contractor 数据 2541小时，动作23个二元键盘分量+121种鼠标类别、360×640/20fps；2B 模型（tokenizer 400M、dynamics 1.6B），训练 256–1024 TPU-v5p。1000个离线学习后的真实游戏评估，60分钟随机世界，Dreamer4 的铁镐29.0%、钻石0.7%（7/1000）；WM+BC 铁镐16.9%、VLA Gemma3 11.2%、均未获钻。作者的 14/16 成功为人在学习模型中交互，不是策略成功。H100 单卡21FPS/9.6秒上下文，表2 21.4FPS/FVD57 相比朴素 baseline .8 FPS/FVD306；这不是实物控制频率。100小时动作配对训练在全部2541小时视频下恢复无动作至全动作之间的 85% PSNR 和100% SSIM。机器人 SOAR 180小时、7D 相对末端动作、256×256/5 FPS，仅模型反事实视频；无真机闭环任务评测。没有独立运行。
