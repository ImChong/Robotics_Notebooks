# Nav2Manip: Bridging Long-Horizon Navigation and Physical Manipulation with a Unified Model

> 来源归档（paper）

- **类型：** paper
- **作者：** Jiahang Liu、Tianyu Xu、Wenbo Cui、Renshuo Chi（前四位同等贡献）、Zhiyong Wang、Lu Yue、Minghan Li、Jiawei Chen、Ruochen Xu、Zhizheng Zhang、He Wang
- **机构：** 北京大学、清华大学、银河通用机器人（Galbot）
- **发布日期：** 2026-12-13（arXiv v1）
- **原文：** <https://arxiv.org/abs/2612.20732v1>
- **PDF：** <https://arxiv.org/pdf/2612.20732v1>
- **项目页：** <https://pku-epic.github.io/Nav2Manip-Web/>
- **入库日期：** 2026-12-23
- **核对范围：** 读完 v1 PDF 25 页，§1–7、补充材料 §8–10（模拟器、完整基准协议、训练/推理架构、消融、RAX 对照、部署）、图1–14、表1–14及引用文献。另核对官方项目页文字、图表和公开的页面 JS。
- **通读：** 已完成

## 关键证据

- §3、§8.3.1、§9：当前三路 RGB + 22 维本体状态 + 指令 + 至多16张头部历史帧；输出50步×11维动作，历史经不对称注意力间接影响动作，CANF 学习每步动作坐标间的相关噪声。
- §8.1：MuJoCo 0.5 ms 步长，物理与 Isaac Sim 离线渲染解耦；专家40Hz命令、20Hz记录，67,449条（293.4h）训练轨迹含30,309条纯专家、37,140条恢复轨迹；不等于论文另述已生成的1000小时以上。
- §8.2–8.5：1,600 个固定场景回合各配两种指令，各400个四类拆分；严格 SR 要求抓取、回到 rest pose 且无违规，CR 忽略违规；仿真推理期间暂停物理。
- 表1、10–12：Nav2Manip Fine/Coarse 严格 SR 45.6/38.5%，π0.5 25.8/20.6%；Fine 最终抓握68.9%、CR61.8%、违规40.3%，不等于全部任务成功。
- §8.5.4：RAX 使用单独的32次探索预算（实际30次、17.9h），50个未见长程子集，过滤自碰撞且每秒查询一次；不能横比完整1600回合的同步模型排序或实时真机性能。
- §10：Galbot G1 真机局域网异步服务端（单 RTX4090），推理0.21s/次、重规划约1.1s；四场景各25次合计58/100。相机曾与实物对齐，并非未做物理系统标定或跨本体迁移。
- §8.6：只覆盖单右臂取物（不含摆放）；只有一种机器人形态，数据受规则专家能力与串行底盘/手臂运动限制。即使 Coarse 指令也有路线提示。

## 对 wiki 的映射

- [Nav2Manip](../../wiki/entities/paper-nav2manip.md)
- [官方项目页核对](../sites/nav2manip-project.md)
