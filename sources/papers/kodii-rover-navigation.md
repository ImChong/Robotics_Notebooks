# An Integrated Open-Source Stack for Vision-Based Autonomous Navigation of Wheeled Rovers

> 来源归档（ingest）

- **类型：** paper
- **作者：** Iaroslav Kolomiets、Iaroslav Sheipak、Mikhail Reppo、Vsevolod Egorov、Viktor Chertopolokhov、Isaac Chairez（六人等贡献，Kolomiets 为通讯作者）
- **机构：** 莫斯科国立大学漫游车队（MSU Rover Team，前四位）；俄罗斯人民友谊大学脑发育与峰值表现研究所（Research Institute for Brain Development and Peak Performance, RUDN University，Chertopolokhov）；蒙特雷科技大学瓜达拉哈拉校区可持续制造先进材料研究所（Institute of Advanced Materials for Sustainable Manufacturing, Tecnológico de Monterrey, Campus Guadalajara，Chairez）
- **版本：** [arXiv:2611.08100](https://arxiv.org/abs/2611.08100)，2026-11-05 v1，2026-11-09 v2；本次以 [v2 PDF](https://arxiv.org/pdf/2611.08100v2) 为准
- **DOI：** [10.48550/arXiv.2611.08100](https://doi.org/10.48550/arXiv.2611.08100)（预印本 DOI）
- **会议：** RiTA 2026 接收，[会议议程](https://ras.papercept.net/conferences/scripts/rtf/RITA26_ContentListWeb_2.html#tp2l_04) 列为 TP2L.4；按完整题名检索出版记录和 Crossref，未核实独立会议论文 DOI
- **许可：** arXiv v2 标注 [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/)
- **项目页：** [MSU Rover Team](../sites/kodii-rover-navigation.md)
- **代码：** [KodII-rover 实现与依赖](../repos/kodii-rover-navigation.md)
- **核对范围：** v2 全 12 页，包括摘要、§1–5、图 1–3、表 1–5 与参考文献；§4 以论文对测试规程的转述为依据，另核对公开目标日志，参考文献 [21] 内部报告无公开地址
- **通读：** 已完成
- **入库日期：** 2026-12-22

## 核心论文摘录

### §2.1–2.2、图 1 和表 1：任务、导航与硬件分层

箭头和路锥观测经任务树变成地图坐标系目标。行驶经过 Nav2，箭头指引的原地搜索由任务树直接发底盘命令。轮式里程计和 IMU 送入 EKF，RTAB-Map 用 RGB-D 与融合里程计更新地图及坐标变换。

- **对 wiki 的映射：** [流程总览](../../wiki/entities/paper-kodii-rover-navigation.md#流程总览)

### §2.3、表 2–3：检测与几何后处理

两类 YOLOv8n 检测框用于后续判向、查表测距和计算方位角。论文分别给出 Ultralytics 测试集 mAP@0.5（0.720）和共同匹配器的逐类 AP，对照 OpenCV 时使用后者。

- **对 wiki 的映射：** [评测结果](../../wiki/entities/paper-kodii-rover-navigation.md#评测结果)

### §3–5、表 4–5：仿真联调、验收及证据边界

Gazebo 用于真车前联调。三次完整任务的规程均记载路锥抵达和自主返航。公开日志记录下发的目标点，验收表按任务要求加权计分。论文未归档连续轨迹或提供物理起点至返航落点的实测误差。

- **对 wiki 的映射：** [评测结果](../../wiki/entities/paper-kodii-rover-navigation.md#评测结果)
