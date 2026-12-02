# EmbodiedExploreGym: Completing Embodied Tasks through Exploration, Interaction, and Memory

- **来源：** arXiv:2611.36464v1，2026-11-26（UTC）。
- **作者：** Yiyan Ji、Ziteng Feng、Jiayi Tian、Qianqian Xie、Jingbo Wang、Jiaming Wang、Hang Zhang、Fei Wang、Yuting Xu、Tianlin Zhang、Xu Hu、Xiuxian Li、Wei Zhang、Mingyang Yin、Jia Lu、Junran Peng、Zhaoxiang Zhang、Mu Xu、Jiaheng Liu。
- **机构：** 南京大学、阿里巴巴高德地图、中国科学院自动化研究所。
- **原文：** [arXiv 摘要](https://arxiv.org/abs/2611.36464v1) · [PDF](https://arxiv.org/pdf/2611.36464v1) · [原文 HTML](https://arxiv.org/html/2611.36464v1) · [项目主页](https://nju-link.github.io/EmbodiedExploreGym.github.io/) · [作者源码](https://github.com/NJU-LINK/EmbodiedExploreGym) · [官方数据](https://huggingface.co/datasets/NJU-LINK/EmbodiedExploreBench)
- **核对范围：** §3–4 环境、工具和数据构建；§5 与附录 A–F 评测协议、行为分析及工具规格；核对日期 2026-12-02。
- **通读：** 已完成
- **源码核对：** [公开实现固定版本](https://github.com/NJU-LINK/EmbodiedExploreGym/blob/66c08859092ebb30e04e35cfd54f83611ae10fcd/src/embodied_explore_bench/run.py)；记录入口和控制流，未复跑完整实验。

## 阅读定位

- §3–4 环境、工具和数据构建；§5 与附录 A–F 评测协议、行为分析及工具规格。
- 数据与实现边界：路径规划和执行由环境提供，无法验证低层碰撞规避或电机控制。学术代码可查看，仓库根目录未见统一许可证，不应把公开可读等同于可自由再分发。
