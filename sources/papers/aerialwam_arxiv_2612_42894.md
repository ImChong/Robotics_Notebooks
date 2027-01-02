# AerialWAM: Reconstructive Aerial World Action Model for Open-world Semantic-level Object-goal Search

- **原文：** [arXiv:2612.42894v1](https://arxiv.org/abs/2612.42894v1) · [PDF](https://arxiv.org/pdf/2612.42894v1) · [HTML](https://arxiv.org/html/2612.42894v1) · [作者源包](https://arxiv.org/src/2612.42894v1)
- **作者：** Tongtong Feng, Binwei Zhang, Jingyan Shi, Xin Wang, Wenwu Zhu（后两位通讯）
- **机构：** 清华大学 Department of Computer Science and Technology, BNRist
- **版本：** 2026-12-26 v1；2027-01-02 核查。
- **核对范围：** v1 10 页正文全部章节、Fig.1–5/Table 1–4、公式及文献列表，PDF SHA256 `7e438177455e61e5ef2d7397b042ab081eddd18f9556807d6b1b51cf638e1340`；源包列表只有 sec/0–5、图表、参考文献和样式，无文中两处承诺的 Appendix；HTML 同样没有 Appendix 节。未找到作者公开项目、代码、权重及补充文件。未独立运行。
- **通读：** 未完成
- **核心结果：** UAV-ON seen SR 34.62±0.60% vs AeroAct 25.25±2.67%；unseen 27.37±0.77% vs 18.97±1.69%。AerialDojo-200K seen 28.02±0.52% vs19.77±1.19%；unseen 37.85±0.57% vs33.56±2.10%。所有主表三次运行均值±样本标准差。AerialDojo unseen FSR 0.16 比 AeroAct 0.09 差，不是全部指标获胜。
- **真实环境：** §4.7 Fig.5 仅室内任务寻找鹰的图片至 1 m 内的单一初步演示，未给真机统计或完整时延。
- **代码/权重：** 截至 2027-01-02未确认公开实现，论文源包为 LaTeX 而非算法代码。
- **对应节点：** [AerialWAM](../../wiki/entities/paper-aerialwam.md)
