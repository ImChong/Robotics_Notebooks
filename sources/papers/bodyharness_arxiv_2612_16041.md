# BodyHarness: An Efficient Path Toward General-Purpose Humanoid Autonomy

- **原文：** [arXiv:2612.16041v1](https://arxiv.org/abs/2612.16041v1) · [PDF](https://arxiv.org/pdf/2612.16041v1) · [HTML](https://arxiv.org/html/2612.16041v1)
- **通读：** 已完成
- **范围：** v1 全 6 页，正文 §I–V、图 1–4、表 I–II 与参考文献；2026-12-10 提交。作者：Zhen Yang、Peizhong Ge、Muzi Wang、Yihan Fang、Ruixiang Wang、Hengyan Liu、Yuxin Tian、Hai Zhang、Haochen Song、Yabin Zhang、Kui Jia。
- **机构：** 香港中文大学（深圳）、跨维智能（DexForce Technology）、香港大学、哈尔滨工业大学（深圳）。
- **发布边界：** 论文正文未列出官方项目页或实现地址。截至 2026-12-12，未核实 BodyHarness 专属公开代码、权重或训练数据；引用的 GPC、SuperMimic 和 Kimodo 不是本论文的实现。

## 核对记录

- §III-A 到 §III-C 与图 2–3 分别给出任务编排、iGPC 技能学习和可选动作修正。共享控制器是为实验机体训练的；任务适配时冻结共享骨干，但遇到世界模型未覆盖的动作，可同时更新世界模型和适配器。
- §IV-A 正文写真机 34/40（85%）；PDF 表 I 的 Overall 写 35/40 和 85%，且四个分项之和恰为 35。两处不一致，不能确定成功次数，也不能把 85% 当作由表内次数算出的值。
- §IV-B 表 II 的模拟结果由四个调参任务与一个留出任务组成；摘要中出现的 96.7% 对应 29/30 的留出任务，不是五项平均。五项合计 149/150（99.3%）；模拟技能直接读取机器人和物体状态。
- §IV-C 图 4 是 MuJoCo 桌面抓取消融，200 ms 回放不是算法的在线推理耗时。§V 所报约 100 A800 GPU 小时仅对应共享运动骨干和任务适配器，不是从头训练 VLM 或端到端部署的开销。
