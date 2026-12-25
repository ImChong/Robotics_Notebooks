# CSG-Nav 论文

- **论文：** <https://arxiv.org/abs/2611.11978>
- **全文：** <https://arxiv.org/pdf/2611.11978v1>
- **版本：** arXiv v1，2026-11-09，35页。
- **作者：** Shoubin Chen、Rui Xu、Zehao Wu、Kai Zhang、Tao Huang、Zhou Liu、Qingquan Li。
- **机构：** 广东省人工智能与数字经济实验室（深圳）、深圳大学（Shenzhen University）。
- **出版记录：** Information Fusion 139 Part B (2027-03), 104937，<https://doi.org/10.1016/j.inffus.2026.104937>。ScienceDirect 公开预览可查，出版版完整正文需组织授权或购买，本次不声称读完出版版。
- **项目页：** <https://xr-ui.github.io/CSGNav.github.io/>
- **代码：** <https://github.com/G-SEI-Lab/CSG-Nav>
- **核对范围：** 通读预印本35页 §1–6、参考文献43条、Fig.1–10、Table1–8、Eq.1–7、Algorithm1；无独立附录。核对出版方预览的题名、作者、卷期、DOI、摘要。
- **通读：** 已完成

## 原文脉络

- §3.2：六视角语义分，将YOLO检测类别/置信与 VLM 场景描述送 LLM，0–10评分。
- §3.3 Eq.2–5：高斯距离先验结合 accessibility mask 和历史偏好/置信两张图加权更新，C'=(C²+w²)/(C+w)，非独立观测数量累加；V0=10/C0=0.2。
- §3.4/3.5、Algorithm1：选角、子任务、RGB-D编号箭头、目标匹配≥0.25 YOLO框、三帧平均世界坐标及1m停止阈值。欧氏几何条件不等同于评测最短路径成功条件。
- §4 Table2：三基准SR/SPL分别58.9/24.5、71.6/29.5、44.3/17.0%；WMNav 58.1/31.2、69.8/27.8、45.4/17.2%。Table3–5为固定100回合、单次每配置分阶段消融；77%不是全量HM3Dv2结果。Table7 4B配置峰值7.74GB、VLM/LLM1.64s、规划/更新16.61s。
- §5 Table8：轮式、RGB-D、Orin64GB本地；室外10/25、室内15/25，合计25/50（据表计算）。高位监控相机另举失败限制，非表内试次。
- §6：无学习置信度模型，初始化敏感，缺乏真机匹配基线和受控光照/动态/传感器劣化评估。

- [CSG-Nav](../../wiki/entities/paper-csg-nav.md)
