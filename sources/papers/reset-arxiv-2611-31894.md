# RESET: One Demonstration, One Verified World, Self-Improved Skills Across Embodiments

- **作者：** Zheng Sun、Zhuo Li、Zhihao Li、Heng Yi Sim、Ge Wang、Ziyue Zhu、Mingkai Jia、Fei Chen。
- **机构：** 香港中文大学、香港中文大学（深圳）、南开大学、香港科技大学。
- **原文：** [arXiv:2611.31894v3](https://arxiv.org/abs/2611.31894v3) · [全文](https://arxiv.org/html/2611.31894v3) · [PDF](https://arxiv.org/pdf/2611.31894v3)。初稿 2026-11-24，v3 修订于 2026-12-07。
- **项目：** [作者项目页](https://zainzh.github.io/RESET/) · [官方源码](https://github.com/ZainZh/RESET)。
- **核对日期：** 2026-12-08。
- **核对范围：** v3 §1–5 与附录 A–G，涵盖一次示范、两路场景核查、固定评分器、训练/采纳/盲测划分、重建缺陷、平台分母和未覆盖任务。
- **通读：** 已完成
- **对应：** [RESET 论文详情](../../wiki/entities/paper-reset-2611-31894.md)。

表 1 源 xTrainer 八任务：50 个盲测布局/任务，97.0% 对 26.8% 一次生成代码、30.8% 逐任务 π0.5、49.8% Diffusion Policy。后两者各用同一组每任务 100 条仿真轨迹；不是等算力或等先验比较。表 2–4：重建核查不是物理辨识保证，13/16 个使策略失效的几何缺陷被发现。表 5：四台真机合计 223/280，G1 只跑四项、13/40；同四项仿真 84%，不能拿所有八项仿真均值对比。
