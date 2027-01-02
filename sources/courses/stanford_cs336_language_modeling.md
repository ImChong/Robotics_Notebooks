# Stanford CS336 · Language Modeling from Scratch

> 来源归档（ingest）

- **类型：** course
- **学期 / 版本：** Spring 2026（课程站另列 Spring 2025、Spring 2024 往期）
- **课程站：** <https://cs336.stanford.edu/>
- **讲义源码：** [stanford-cs336/lectures](https://github.com/stanford-cs336/lectures)
- **源码归档：** [sources/repos/stanford_cs336_lectures.md](../repos/stanford_cs336_lectures.md)
- **课程站归档：** [sources/sites/stanford_cs336_language_modeling.md](../sites/stanford_cs336_language_modeling.md)
- **入库日期：** 2026-10-24
- **一句话说明：** Stanford 从零构建语言模型课程，贯穿预训练数据处理、Transformer 构建、训练、评估与部署；课程讲义仓库同时包含可执行 Python 讲座与 PDF 讲座材料。

## 课程定位

官方课程站将课程描述为覆盖语言模型完整开发流程的课程，从预训练数据收集与清洗、模型构建，到训练、评估和部署。课程站列出 Python、深度学习和系统优化等先修要求。

## 资料入口

- **课程页面与安排：** <https://cs336.stanford.edu/>
- **讲义仓库：** <https://github.com/stanford-cs336/lectures/tree/main>
- **往期课程：** 课程站提供 Spring 2025 与 Spring 2024 入口；每期内容以对应页面为准。

仓库 README 区分可执行的 lecture_XX.py 与非可执行的 lecture_XX.pdf。可执行讲座按 README 使用 uv sync 配置环境，并通过 python execute.py -m lecture_01 生成讲座 trace；本地查看还依赖 edtrace 前端。

## 同名课程辨析

当前官方课程站明确标注 **CS336: Language Modeling from Scratch**。本仓库已有一条第三方 Physical AI 清单索引曾将同一根域名记为「CS 336 — Robot Learning」；该清单摘要与当前官方页面内容不一致，引用机器人学习课程时应先核对课程身份，勿将两门课程混为一谈。

## 参考来源

- [Stanford CS336 官方课程站](https://cs336.stanford.edu/)
- [stanford-cs336/lectures README](https://github.com/stanford-cs336/lectures)
- [课程站归档](../sites/stanford_cs336_language_modeling.md)
- [讲义仓库归档](../repos/stanford_cs336_lectures.md)

## 2027-01-02 更新：Spring 2026 官方课程资源索引

- **机构：** 斯坦福大学（Stanford University）
- **授课教师：** Tatsunori Hashimoto、Percy Liang；助教 Herman Brunborg、Marcel Rød、Steven Cao。
- **视频：** [官方 YouTube 播放列表](https://www.youtube.com/watch?v=JuoVZkPBiKk&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV)（课程主页明确链接相同列表；未逐集核对视频数量、时长或观看内容）
- **课程范围：** 19 场编号授课（其中 2 场客座），17 场有独立课件入口（9 份交互 Python 讲义、8 份 PDF），5 月 25 日停课。课程项目并非机器人学习课。
- **核对范围：** 通读 Spring 2026 官方完整课程主页（日程、教学规则、五项作业、先修条件），逐项核对官方链接与仓库 README、LICENSE 状态；获取五份主要作业 PDF 并提取版本、页数及章节任务（本次为索引级核查，未逐页研读 158 页完整作业手册、全部讲义或视频，未完成训练实验）。
- **通读：** 已完成

### 讲次索引

| 讲次 | 日期 | 主题 | 课件 |
|---|---|---|---|
| 01 | 03-30 | 绪论与分词 | [交互讲义](https://cs336.stanford.edu/lectures/?trace=lecture_01) |
| 02 | 04-01 | PyTorch、FLOPs、显存与算术强度 | [交互讲义](https://cs336.stanford.edu/lectures/?trace=lecture_02) |
| 03 | 04-06 | 架构与超参数 | [PDF](https://github.com/stanford-cs336/lectures/blob/main/lecture_03.pdf) |
| 04 | 04-08 | 注意力替代方案、MoE | [PDF](https://github.com/stanford-cs336/lectures/blob/main/lecture_04.pdf) |
| 05 | 04-13 | GPU、TPU | [PDF](https://github.com/stanford-cs336/lectures/blob/main/lecture_05.pdf) |
| 06 | 04-15 | GPU kernel、Triton | [交互讲义](https://cs336.stanford.edu/lectures/?trace=lecture_06) |
| 07 | 04-20 | 并行训练（Percy） | [交互讲义](https://cs336.stanford.edu/lectures/?trace=lecture_07) |
| 08 | 04-22 | 并行训练（Tatsu） | [PDF](https://github.com/stanford-cs336/lectures/blob/main/lecture_08.pdf) |
| 09 | 04-27 | 缩放规律 | [PDF](https://github.com/stanford-cs336/lectures/blob/main/lecture_09.pdf) |
| 10 | 04-29 | 推理 | [交互讲义](https://cs336.stanford.edu/lectures/?trace=lecture_10) |
| 11 | 05-04 | 缩放规律 | [PDF](https://github.com/stanford-cs336/lectures/blob/main/lecture_11.pdf) |
| 12 | 05-06 | 评估 | [交互讲义](https://cs336.stanford.edu/lectures/?trace=lecture_12) |
| 13 | 05-11 | 数据来源与数据集 | [交互讲义](https://cs336.stanford.edu/lectures/?trace=lecture_13) |
| 14 | 05-13 | 过滤、去重、混合与合成数据 | [交互讲义](https://cs336.stanford.edu/lectures/?trace=lecture_14) |
| 15 | 05-18 | 中/后训练与 SFT/RLHF | [PDF](https://github.com/stanford-cs336/lectures/blob/main/lecture_15.pdf) |
| 16 | 05-20 | RLVR 后训练 | [PDF](https://github.com/stanford-cs336/lectures/blob/main/lecture_16.pdf) |
| 17 | 05-27 | 对齐与多模态 | [交互讲义](https://cs336.stanford.edu/lectures/?trace=lecture_17) |
| 18 | 06-01 | Daniel Selsam 客座讲座 | 官网未单列课件 |
| 19 | 06-03 | Dan Fu 客座讲座 | 官网未单列课件 |

第 2 讲另有 [录制版交互讲义](https://cs336.stanford.edu/lectures/?trace=lecture_02_recording)。

### 五项作业

| 作业 | 核心实践 | 官方仓库 | 2026 作业手册 |
|---|---|---|---|
| A1 | 从零构建 LM；BPE、Transformer、交叉熵、AdamW、训练与 checkpoint | [代码](https://github.com/stanford-cs336/assignment1-basics) | [PDF](https://github.com/stanford-cs336/assignment1-basics/blob/main/cs336_assignment1_basics.pdf)（v26.0.3，47 页） |
| A2 | 性能剖析、激活重计算、Triton FlashAttention-2、DDP、优化器与参数分片 | [代码](https://github.com/stanford-cs336/assignment2-systems) | [PDF](https://github.com/stanford-cs336/assignment2-systems/blob/main/cs336_assignment2_systems.pdf)（v26.1.3，48 页） |
| A3 | 使用等 FLOPs 实验拟合 scaling law；给定预算预测模型规模和超参数 | [代码](https://github.com/stanford-cs336/assignment3-scaling) | [PDF](https://github.com/stanford-cs336/assignment3-scaling/blob/main/cs336_assignment3_scaling.pdf)（v26.0.5，8 页） |
| A4 | Common Crawl HTML 转文本、质量/隐私过滤、MinHash/LSH 去重、训练对照 | [代码](https://github.com/stanford-cs336/assignment4-data) | [PDF](https://github.com/stanford-cs336/assignment4-data/blob/main/cs336_assignment4_data.pdf)（v26.0.1，16 页） |
| A5 | GSM8K 提示基线、GRPO、奖励与优势归一化、off-policy 重要性加权 | [代码](https://github.com/stanford-cs336/assignment5-alignment) | [PDF](https://github.com/stanford-cs336/assignment5-alignment/blob/main/cs336_spring2026_assignment5_alignment.pdf)（v26.0.0，39 页） |

- A1 README 标题仍写 Spring 2025，但官方链接指向的 PDF 封面为 Spring 2026 v26.0.3；版本认 PDF，不把旧 README 标题当作旧课程。
- A5 课程站 Optional Part 2 仍链接 2025 文件（实测 404）；仓库 README 指向 2026 的 [可选安全对齐/RLHF 补充手册](https://github.com/stanford-cs336/assignment5-alignment/blob/main/cs336_spring2026_assignment5_supplement_safety_rlhf.pdf)（实测 200）。
- 官网概述提及 SFT，但 A5 主要手册的实践重点是 reasoning RL；SFT/RLHF/DPO 不应描述为五项必做实验的统一要求。
- A3 学生 API 需要课程身份，自学者可走 README 的本地/自建服务路径；A4 官方最终训练配置是 8 张 B200，不应推断单张消费级 GPU 可以完整复现。
