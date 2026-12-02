# RIFT: How Faithfully Can Agents Reconstruct Interactive Worlds?

- **来源：** arXiv:2611.41314v1，2026-11-30（UTC）。
- **作者：** Junhao Wu Haoyun Yang Yixiao Huo Alex Zhou Yongchao Chen。
- **机构：** 清华大学、重庆大学、中国科学院大学。
- **原文：** [arXiv 摘要](https://arxiv.org/abs/2611.41314v1) · [PDF](https://arxiv.org/pdf/2611.41314v1) · [原文 HTML](https://arxiv.org/html/2611.41314v1) · [项目主页](https://rift-team.github.io/) · [作者源码](https://github.com/JunhaoWu7/RIFT) · [官方数据](https://huggingface.co/datasets/JunhaoWu7/RIFT)
- **核对范围：** 正文 §2–5 数据、评分和对照；附录 A–C 授权、复建与真机协议；核对日期 2026-12-02。
- **通读：** 已完成
- **源码核对：** [公开实现固定版本](https://github.com/JunhaoWu7/RIFT/blob/6d9aa1381813923fa8c159fd7c15fac3b2d83064/r2s/cli.py)；记录入口和控制流，未复跑完整实验。

## 阅读定位

- 正文 §2–5 数据、评分和对照；附录 A–C 授权、复建与真机协议。
- 数据与实现边界：评测容器和 Apache-2.0 源码已公开；数据逐来源授权，66 个 ScanNet++ 任务需独立取得扫描并本地生成。单视角遮挡处无唯一解，仿真得分不能替代真实接触验证。
