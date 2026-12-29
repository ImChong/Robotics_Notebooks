# Review of the BCI Competition IV

- **作者：** Michael Tangermann、Klaus-Robert Müller、Ad Aertsen、Niels Birbaumer、Christoph Braun、Clemens Brunner、Robert Leeb、Carsten Mehring、Kai J. Miller、Gernot R. Müller-Putz、Guido Nolte、Gert Pfurtscheller、Hubert Preissl、Gerwin Schalk、Alois Schlögl、Carmen Vidaurre、Stephan Waldert、Benjamin Blankertz
- **机构：** 柏林工业大学、高丽大学、弗莱堡大学、图宾根大学、Ospedale San Camillo、特伦托大学、格拉茨工业大学、加州大学圣地亚哥分校、洛桑联邦理工学院、帝国理工学院、华盛顿大学、汉堡-埃彭多夫大学医学中心、阿肯色大学医科大学、Wadsworth Center、Albany Medical College、圣路易斯华盛顿大学、伦斯勒理工学院、纽约州立大学 Albany、奥地利科学技术研究所、伦敦大学学院（论文按23个署名单位列出）。
- **原文：** <https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2012.00055/full>
- **DOI：** 10.3389/fnins.2012.00055；Frontiers in Neuroscience 6:55，2012-07-13；PMID 22811657。比赛是 2008 年。
- **数据：** <https://www.bbci.de/competition/iv/>（2026-12-29 HTTP 200，数据说明、下载入口及结果/真值链接可见；未下载全量包或重跑竞赛）。
- **核对范围：** 2026-12-29 出版社全文 §1–10、Table 1–5、正文图与图注、Appendix A.1–A.2/Table A1–A4、参考文献与许可。未重跑参赛代码或逐个下载数据。
- **通读：** 已完成

## 原文摘记

- §1–2：向参赛者提供 calibration EEG/MEG/ECoG 和标签；评测信号标签保密，指定指标，原竞赛要求算法因果性（不得访问未来测试样本）。如今真值已公开，不能把在已知测试结果上反复调参的分数与原盲榜直接比较。
- §3–4：Data 1 连续无 cue 的运动想象+无控制，4健康受试者真实数据（另3组合成）。总览表写64 EEG，方法实际59 EEG positions，原始1000 Hz并给100 Hz版本；200标注训练 trials。仅真实数据用于排名。24 submissions，赢家 filter-bank CSP+互信息特征+径向基网络，均方误差0.382（预测恒0约0.5；非准确率）。人工数据模拟背景、漂移、ERD、beta振荡、幅度不对称与伪迹，不可据此等同真实世界。
- §5：Data 2a 九人、不同天两 session，每session 6 runs×48=288 trials（左右手/双足/舌）；22 EEG+3 EOG，250 Hz，0.5–100 Hz、50 Hz notch；EOG只供伪迹校正不可直接分类。每样本输出四类，伪迹排除，指标 kappa，随机预期0；最佳0.57，次优0.52，均为九人平均。
- §6：Data 2b 九人、五 sessions，前两次无反馈、后三次反馈；前三次训练、后两次测试。3 bipolar EEG（C3/Cz/C4）+3 EOG、250 Hz，持续二类输出、artifact-free trials kappa；最高0.60、次高0.58，赢家预处理2 s延迟显著限制在线控制。
- §7：Data 3 两健康者实际右手/腕向四方向运动，10 MEG传感器原625 Hz、滤波后400 Hz；每人160标注训练（40/方向）与74/73测试；最佳竞赛平均46.9%准确率，事后低通 RLDA 62%，不是同盲测排行榜。
- §8：Data 4 三位癫痫临床监测患者，指屈曲实测手套与 ECoG 同步通过 BCI2000 记录，ECoG 62/48/64 channels，1000 Hz。每人10 min前6:40训练、后3:20测试；输出5指但无名指不计分，取3人×4指=12 Pearson r均值。赢家0.46，次优0.42，属于回归相关系数而非准确率。
- §9–10：无控制识别仍不足；非因果滤波、预处理等待、域漂移、干电极与多模态同步值得继续研究。比赛只检验信号处理/分类，不能证明实际闭环 BCI 任务成功。
- Appendix：2a GDF训练/测试 A01T–A09T、A01E–A09E 与事件码，A04T EOG块短；2b A3/A4按会话文件/事件编码，B0102T/B0504E无 EOG块。实际读取 GDF 应保留标记、事件时钟和缺失信息。
- 对 wiki 的映射：[BCI Competition IV](../../wiki/entities/paper-bci-competition-iv-tangermann-2012.md)
