# BrainToken 官方项目页

- **官网：** <https://www.brainmu.com/>（当前跳转 BrainToken 页面） · <https://brainmu.com/braintoken>
- **团队：** 北京智源人工智能研究院（BAAI），BrainMU Team
- **代码：** <https://github.com/BAAI-Brain-Inspired-Group/braintoken>
- **模型：** <https://huggingface.co/collections/baai-brain/braintoken-1221>
- **数据平台：** <https://brainrosetta.baai.ac.cn/>
- **通读：** 已完成
- **核对范围：** 项目官网可获取的完整 HTML 正文（概览、结构、token 重建与码本、评估、三个既有分析复跑、MCP 演示、BrainRosetta、发布路线、例示数据授权），与 GitHub README、模型卡交叉核对；另核查项目页实际图表数据 assets/evaldata.js、assets/repdata.js 与 assets/data.js。交互图与演示为团队提供证据，不等同独立论文或完整日志；项目页明确 BrainMU 1.0 Technical Report 尚待发布，未见正式原文 PDF/arXiv。
- **核验日期：** 2026-12-25

## 发布边界

四个独立参数模型（human / monkey / mouse / behavior）共享架构风格；每个模型各有八个码本，模型内跨模态使用同一个码本组。官网将其称为统一架构和统一 token 表示，并未证明跨模型相同 ID 有相同语义；底层基础模型预览仍为路线图阶段。旧版 Brainμ0 是 2026-08 小鼠 tokenizer，此次 1221 版本在独立仓库公开。

示范使用真实公开神经科学实验。官网称将原始与 token 重建的信号送入同一分析流程，在 IBL 小鼠 spike 脑区决策解码和 Cogitate fMRI/iEEG 类别解码中复现主要结论；未给覆盖全任务的可独立审计技术报告。具身应用示范中，HumanCOIN 32ch 工作台片段的一种腕运动解码 r=0.475，相较带功率 -0.019，但 128ch 餐盘片段眼动速度的带功率 r=0.652 优于 BrainToken 的 -0.528；演示报告七目标校正后 q=0.067，不能读作所有脑信号和动作之间都具有稳健对应或已实现机器人控制。

BrainRosetta 提供 token 数据入口；Brainμ-MCP 是另外的工具接口（本页不等于核验其独立仓实现）；BrainMU 1.0 完整基础模型与技术报告仍待公布。官方模型集合只列四个权重仓，不是训练数据全集。

## 官方图表数据核查

[evaldata.js](https://brainmu.com/assets/evaldata.js) 共 60 个 dataset×metric 条目：42 正、17 负、1 零（人 14/23 正，猴 15/20 正，小鼠 13/17 正）；gain 为页面所用相对基准增益，既有准确率、R²、误差、bps 等不同指标，也有不同模型及 Linear Probing、GRU、LoRA、Fine-tuning 等评估协议，不能合成一个成功率或同条件排行榜。小鼠 IBL spike encoding gain=-0.3037，Allen natural scenes gain=0.8164；不等同 -30.37/+81.64 个准确率百分点。 [repdata.js](https://brainmu.com/assets/repdata.js) 的三项 fMRI 映射 raw 与 rebuilt 相关 r=0.986/0.987/0.852，Dice=0.913/0.909/0.691；图上 participantR 与 group map r 的定义不同，不能将后者理解为每个受试者的相关。官网 [data.js](https://brainmu.com/assets/data.js) 明确标注模拟信号用于示意图，不是新增真实采集数据。
