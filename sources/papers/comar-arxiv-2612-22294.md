# CoMaR: Collecting Contact Map Representation for Cross-Embodiment Dexterous Manipulation

- **论文：** [arXiv:2612.22294v2](https://arxiv.org/abs/2612.22294v2)，2026-12-22
- **作者：** Jia Zuo、Tianhao Long、Yuyang Cai、Shiqi Pan（共同一作）、Junyi Chen、Jitong Li、Bo Huang、Jiazheng Liao、Meiqiang Shi、Zhengpeng Zhai、Wenjun Chen、Wensheng Wang、Chuanyu Li、Shuyi Wu、Wenguang Wang
- **机构：** 强脑科技（BrainCo）
- **项目页：** <https://braincotech.github.io/brainco-revohuman-sdk/techreport/#report>
- **代码（采集 SDK）：** <https://github.com/BrainCoTech/brainco-revohuman-sdk>
- **数据：** <https://huggingface.co/datasets/BrainCoTech/BrainCo-CoMaR-RevoHuman>
- **通读：** 已完成
- **核对范围：** arXiv v2 全文 6 页，§I–VII、Eq.1–3、Fig.1–8、Table I、34 条参考文献；扩展官方技术报告见 [原始报告归档](../sites/brainco-comar-techreport.md)。无论文独立附录。
- **核验日期：** 2026-12-25

## 核读记录

采集架构为 21 编码器/手、14 个触觉环/手、241 taxels/手、3 个外部追踪器、头部双目与双腕相机，统一时钟。把链接局部 taxel 位置与法向通过 FK、外部跟踪与头相机变换转成时序接触场，不需要物体位姿。论文将跨手接触接口作为假设，未训练或部署跨具身接触策略；Real-to-Sim 回放仅消耗腕位姿与角度，不使用触觉。UTIT 左手静态 50 holds 的平均位置误差 5.26 vs 19.82 mm，不能代表动态全指测量或逐 taxel 力标定精度。完整报告对这些边界有更具体说明。75 任务每条件各 10 次尝试，98.5%/99.6%/47.1% 分别是戴手套、裸手视频和双臂机器人遥操作的采集任务成功率，不是神经策略泛化。1000 成功段录制时间归一口径 4.6/3.9/20.5 h，而非实际完成了各 1000 次。
