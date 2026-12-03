# CodingDINO 原文核对（arXiv:2611.40817v1）

- **标题：** CodingDINO: Learning to Represent What We See as Code with Agentic Reinforcement Learning
- **作者与日期：** Qize Yu 等，2026-11-30 提交。作者单位含小鹏汽车、北京大学、香港大学、中国科学院、清华大学、香港科技大学（广州）和新加坡国立大学；论文不代表各机构产品计划。
- **原文：** [摘要](https://arxiv.org/abs/2611.40817v1) · [PDF](https://arxiv.org/pdf/2611.40817v1) · [HTML](https://arxiv.org/html/2611.40817v1)。
- **项目页：** <https://skywalker-yqz.github.io/CodingDINO/>；有静态与动画重建示例。
- **代码（Apache-2.0，第三方组件各有许可）：** [固定提交](https://github.com/Skywalker-yqz/CodingDINO/tree/288f5758c881455f054399db716e20729c413cca)。
- **权重：** [固定 Hugging Face 修订](https://huggingface.co/Skywalker0410/CodingDINO/tree/58c4a638993b90bf7bcf1369577dea30aebb3926)，公开 BF16 Safetensors，约 277.8 亿参数，卡片标注 Apache-2.0、底座 Qwen3.8-27B。外部数据及评分模型许可不随代码许可转移。
- **核对范围：** v1 PDF 27 页正文、附录 A–D、项目页、固定代码的推理入口／代理／工具网关／训练与评测说明及 Hugging Face 权重元数据。未下载整套权重，未运行 GPU 推理、训练或评测；公开脚本不代表所需媒体、训练轨迹、渲染环境和外部评分权重都已打包。
- **通读：** 已完成

## 证据索引

- §3、附录 B：任务指定输入与匹配渲染条件；通过执行检查的教师轨迹用于 SFT，同一环境内在线采样做 GRPO。无有效提交时奖励为零。
- §4、附录 A：六套基准、各选两项指标，与本工作其他检查点分开排序。动态基准中，两项视频到代码指标分别较 Opus 5.5 高 0.050 和 0.075；3DHarnessBench 并非领先。
- §4.2、附录 A.1/B.4：85.4% 是 12 项单次与多轮分数的等权比率。Token 成本为固定 90 对样本；达到教师质量的图使用另行筛选的 70 对，不作总体结论。
- 附录 D：可编辑重建的案例演示，不是物理动力学、可交互资产或机器人闭环验证。
