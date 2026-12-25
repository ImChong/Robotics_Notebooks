# BSC-Nav（类脑结构化空间记忆导航）

- **类型：** 论文
- **论文：** [arXiv:2508.17198](https://arxiv.org/abs/2508.17198)
- **版本：** Nature Communications 17:8061 · 2026-06-27 · DOI 10.1038/s41467-026-74358-5
- **机构：** 清华大学、北京航空航天大学
- **作者：** Shouwei Ruan、Liyuan Wang、Caixin Kang、Qihui Zhu、Songming Liu、Xingxing Wei、Hang Su
- **项目页：** <https://www.nature.com/articles/s41467-026-74358-5>
- **代码：** <https://github.com/Heathcliff-saku/BSC-Nav>
- **核对日期：** 2026-12-25
- **核对范围：** 正式文章 Europe PMC JATS XML 全文正文、表图说明、方法、数据及代码可用声明；arXiv PDF 40 页 §1–4 与附录 A–B 可读，核对提示模板与补充图。正式版独立 Supplemental Information 的 Springer CDN HTTP503，PMC PDF URL 返回 HTML，Europe PMC supplementaryFiles 45s 超时，未取得原始 trial tables/source xlsx 与补充视频；未声称读完这些独立附件。官方 sim 分支 README、create_memory_for_dataset.py、objnav_benchmark.py、BSCAgent.py、memory_2.py；phy 分支 467466ef685d9b31f5a4f95f20fe9d69baf8f400 README 和 Agent.py、Agent_client.py、lowlevel.py、memory_creater.py 核对。正式 JATS XML：<https://www.ebi.ac.uk/europepmc/webservices/rest/PMC13454140/fullTextXML>。
- **通读：** 未完成

## 核心摘录（释义）

1. 地标存类别、3D 世界坐标、检测置信度、GPT-4o 场景描述；DINOv2 patch feature 经深度和位姿反投影进体素地图，surprise-driven update 对新信息优先保留。工作记忆把文字目标经描述补全/Stable Diffusion 3.5 想象视觉模板再编码，和记忆 feature cosine 检索并 DBSCAN 聚类，融合候选置信和距离排序；到达后 360° 扫描 + CLIP 找最佳视角 + GPT-4o 验证。模拟 Habitat shortest path 使用场景 mesh，物理 A* occupancy + TEB 连续底盘速度，GPT-o3 用于分解长指令。
2. 实验与具体条件：见独立实体的实验表。
3. 不具备无需探索的零样本定位保证；地图需要 RGB-D、位姿、初次扫描时间与可靠坐标。模拟 shortest-path 使用 mesh 几何，真机对照不同低层机制，不宜把高层检索效率当成无地图在线控制。正式文章主文与预印本附录已看，正式版单独补充信息未取得且真实逐回合原始数据未核；保留 draft、待补读。

## 对 wiki 的映射

- [独立知识实体](../../wiki/entities/paper-bsc-nav.md)
- [官方仓核查](../repos/bsc-nav.md)
- [项目页核查](../sites/bsc-nav.md)
