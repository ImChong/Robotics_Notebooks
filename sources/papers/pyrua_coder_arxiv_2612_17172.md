# PyRUA-Coder 1.0: Towards a Real-Time Open-World Robot-Use Agent

- **原文：** [arXiv v1](https://arxiv.org/abs/2612.17172v1) · [HTML](https://arxiv.org/html/2612.17172v1) · [PDF](https://arxiv.org/pdf/2612.17172v1)，2026-12-10 提交。
- **作者与机构：** Ruiyang Si、Guodong Lv、Jiayu Huang 等（前三位共同贡献），Daquan Zhou 通讯；北京大学 DAGroup、NVIDIA、Magenta Labs, Impossible Inc.。
- **项目：** [主页与真机录像](https://dagroup-pku.github.io/PyRUA-Lean/coder/)。
- **核对范围：** 正文 §§1–7、图 1–11、表 1–7，重点区分监督微调消融、跨基准对照与真机统计。
- **通读：** 已完成
- **开放范围（2026-12-12）：** 官方 [Coder 发布说明与源码核对](../repos/pyrua_coder_harness_20261212.md)确认公开评测 harness 和托管 27B API，未公开 27B 权重、训练代码及数据、真机工作站与论文中的 FP8 服务栈。[旧 4B v0.1 模型卡](https://huggingface.co/DAGroup-PKU/PyRUA-Lean-Coder-v0.1-4B)对应另一篇报告（arXiv:2610.01939），其许可不代表 1.0 权重开放。

§§2–3 给出统一接口和仿真后训练；§4.2 的 6.6 与 12.1 个百分点是相同训练轨迹的 SFT 注释消融。§4.3 的 RoboTwin 2.0 结果从 250 个评测起点中排除 5 个未通过基准可行性检查的种子。§5 与表 7 的两项真机结果按终态录像评分，论文记录误报、保护停机和服务断连。本次为文档核对。
