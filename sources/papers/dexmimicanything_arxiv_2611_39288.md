# DexMimicAnything — 论文原文归档

- **类型：** arXiv 预印本
- **原文：** [arXiv:2611.39288v1](https://arxiv.org/abs/2611.39288v1) · [PDF](https://arxiv.org/pdf/2611.39288v1) · [HTML](https://arxiv.org/html/2611.39288v1)
- **项目主页：** [DexMimicAnything](https://dexmimicanything.github.io/) · [发布状态归档](../sites/dexmimicanything.md)
- **作者：** Han Yang、Jielin Wu、Liang Heng、Xiangrui Jiang、Siqiao Huang、Yide Liu、Guanqi He、Xiaohan Liu；前三位同等贡献，Jielin Wu 为项目负责人。
- **机构：** 舞肌科技（Wuji Technology）
- **v1 提交日期：** 2026-11-29
- **核对范围：** v1 全文 9 页（正文 I–V、图 1–4、表 I–VIII、附录 A–C），核对数据划分、接触奖励、训练与真机协议。
- **通读：** 已完成

## 阅读摘记

1. 表 II：DexEmpla 的训练集为 34 件基础几何物体、5,041 条轨迹、40.1 小时。评估集分 315 条训练物体留出参考和 9 件新物体的 120 条参考，与真机五种工具的实验不是同一集合。
2. §III：指关节做参考残差控制，腕部直接跟随参考；用双腕坐标系中的同一表面点配对编码局部几何。训练中物体奖励由参考支撑标签和多指接触共同门控。
3. 表 III–V：区分仿真全帧位姿达标、真机完整任务成功、真机阶段进度。真机两种模式每任务各 15 次、不重试，预录跟踪与在线人工调整分别报告。
4. §V：动捕依赖、薄片和腕–指协调是明确边界。论文承诺发布 DexEmpla，不等于已有可下载的全量数据。

对应知识页：[DexMimicAnything](../../wiki/entities/paper-dexmimicanything.md)。
