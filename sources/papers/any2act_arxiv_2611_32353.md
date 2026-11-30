# Any2Act: Scaling In-Context Robot Learning from Heterogeneous Demonstrations

- **版本：** arXiv:2611.32353v1，2026-11-24 提交。
- **作者：** Ziang Ren、Zifan Wang、Zhuoyang Li、Benhao Qin、Haoyang Li、Qingtao Liu、Xuchuan Chen、Zekun Qi、He Wang、Yanchao Yang、Li Yi。
- **机构：** 香港大学、清华大学、北京大学、上海期智研究院、银河通用。
- **核对日期：** 2026-11-30。
- **核对范围：** arXiv v1 官方 PDF 全文（§1–5），附录 A–G 的模型时延、进度回退、适配器、预训练数据、示范转换、评测口径与局限；同时核查作者项目页资源、方法图与演示目录。
- **通读：** 已完成

- [arXiv 摘要与版本](https://arxiv.org/abs/2611.32353v1) · [PDF](https://arxiv.org/pdf/2611.32353v1) · [HTML](https://arxiv.org/html/2611.32353v1)
- [官方项目页与演示](https://any2act.github.io/)

## 原文定位

- **§3、图 2–3：** 同任务机器人轨迹配对预训练；异源示范先转入执行者视角、状态和动作空间，再用冻结底座上的小型适配分支读入。
- **§4、表 2–6：** Galbot G1 任务泛化与技能扩展须分开；评测时有示范的上下文策略不能与仅有语言的 VLA 视为同输入。74%–91% 是异源结果相对同本体示范的成功率保留比例。
- **附录 A–B、表 S1：** 四步去噪模型在单 H200 的动作块计时，及三视角在线跟踪、候选回退与窗口覆盖。
- **附录 E–G：** 转换可能需要人工核对、资产和标定；新增示范来源不等于任意机器人可直接当执行者，接触力和触觉未建模。

## 公开状态

官方项目页公开论文、方法图和视频；代码和模型入口均标为 Coming soon。未核实可下载的全量预训练数据或可运行的 Any2Act 实现；上游 Cosmos 和相关项目仓库不等于 Any2Act 发布。
