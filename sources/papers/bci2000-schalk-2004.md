# BCI2000: A General-Purpose Brain-Computer Interface (BCI) System

- **作者：** Gerwin Schalk、Dennis J. McFarland、Thilo Hinterberger、Niels Birbaumer、Jonathan R. Wolpaw
- **机构：** Wadsworth Center（纽约州卫生部）、图宾根大学、特伦托大学、纽约州立大学 Albany
- **原文：** [正式出版 DOI](https://doi.org/10.1109/TBME.2004.827072)；[作者机构存档PDF](https://www.neurotechcenter.org/sites/default/files/misc/schalk2004.pdf)
- **版本：** IEEE Transactions on Biomedical Engineering 51(6), 1034–1043, 2004-06，PMID 15188875。
- **核对范围：** 2026-12-29 获取作者机构 PDF（10 页），核对全文 §I–V、Fig.1–4、Table I、参考文献和作者附录信息。未复现采集或用户实验。
- **通读：** 已完成

## 原文摘记

- §I–II：将 BCI 通用职责拆成 Source、Signal Processing、User Application、Operator。Source 按数据块启动周期，是系统时钟；记录原始数据、参数与事件标志使离线分析可重建。模块用 TCP/IP 上的通用协议通信，应用产生事件再回传 Source；Operator 配置参数、启停并显示结果。模块无固定通道/采样率上限承诺，实际受硬件和工作负载限制。
- §III：当时用 C++ / Borland Builder、Windows 2000/XP。Source 有 ADC、EEG 放大器与信号生成器；处理链支持校准、空间滤波、AR 谱估计、线性分类与归一化，也有慢波、诱发电位、spike 等不同算子。应用包括游标任务、评估、视听刺激、P300 字符选择。并非无条件互换（例如 P300 必须有相应刺激、在线自适应依赖反馈）。
- Table I / §IV-A：两台历史 PC（Athlon 1.4 GHz 与 Pentium4 2.53 GHz），16/64 路 160 Hz 谱估计及 16 路25 kHz spike 检测；分别每秒16/16/25个数据块。作者报告所有配置的平均输出延时15.11 ms，输出延迟标准差0.75 ms，系统时钟 jitter 4.31 ms，平均处理负载不超过59%。延时从采完一个 block 起而非刺激到动作执行；不是今天硬件的性能保证或 p99。
- §IV-B、Fig.4：感觉运动节律（8–12、18–26 Hz）控制游标，78人各使用4–300 sessions；慢皮层电位（SCP）控制游标，示例每任务280 trials 作平均；P300 拼写展示15次刺激的平均和175 ms刺激间隔。作者称在线效果与此前专用系统相当；不是单一全平台准确率或机器人的验收。
- §V：平台意图支持可重复比较与离线重建，不能将研究验证直接当临床产品或硬实时保证。2004 年文章许可叙述为科研/教学免费；目前官方文档描述 GPL 与注册要求，见 [当前官方文档核对](../sites/bci2000-official-docs.md)。
- 对 wiki 的映射：[BCI2000](../../wiki/entities/paper-bci2000-schalk-2004.md)
