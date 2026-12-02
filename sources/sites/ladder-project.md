# LADDER 官方研究页

- **类型：** site
- **项目页：** <https://ladderrobotics.ai/> · [研究细节](https://ladderrobotics.ai/research)；论文早期入口为 <https://ladder.insait.ai/>。
- **论文：** [arXiv:2610.18053v1](https://arxiv.org/abs/2610.18053v1) · [论文归档](../papers/ladder_arxiv_2610_18053.md)。
- **源码：** [insait-institute/ladder](https://github.com/insait-institute/ladder) · [仓库核查](../repos/ladder-insait.md)。
- **模型与数据：** [作者 Hugging Face 集合](https://huggingface.co/collections/INSAIT-Institute/ladder-6abbbddc46691080f5d954c8)；另见 [回合记录](https://huggingface.co/datasets/INSAIT-Institute/LADDER-Evaluation-Episodes)、[离线 VLM 基准](https://huggingface.co/datasets/INSAIT-Institute/LADDER-Offline-VLM-Benchmark)、[Bridge 策略权重](https://huggingface.co/INSAIT-Institute/LADDER-Bridge-Policy)。
- **开放核验：** 2026-12-02 已核验官网、GitHub 固定版本与三份 HF 卡片，未下载完整视频或模型。公开的仿真套件、评测代码、Bridge 基线及日志与预印本的未来发布措辞应按实际发布区分。
- **成绩读法：** 研究页同时列 Overall（合并三套件回合）和 Suite mean（三套件等权，网站榜单口径）；GPT-Policy 分别为 62.0% 和 63.3%。LADDER-Lite 只有 10 个任务，不提供与全榜相同口径的 Overall。官网成本只计托管 VLM API，不含仿真器和低层策略 GPU。
- **知识节点：** [LADDER](../../wiki/entities/paper-ladder-long-horizon-benchmark.md)。
