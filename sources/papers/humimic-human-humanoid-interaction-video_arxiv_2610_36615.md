# HumiMimic（arXiv:2610.36615）

> 来源归档（paper）

- **标题：** HumiMimic: Mimetic Embodiment Transfer of Human–Humanoid Interaction from In-the-Wild Videos
- **论文：** <https://arxiv.org/abs/2610.36615>
- **核对版本：** [arXiv v2 全文](https://arxiv.org/html/2610.36615v2)，2026-10-29；核对正文方法、实验及局限。
- **作者：** Nghia Le, Khang Nguyen, Ba Long Tran, Thi Quynh Nhu Pham, Binh X. Nguyen, Tuong Do, Erman Tjiputra, Hoan Nguyen, Tung D. Ta, Baoru Huang, Hai-Nguyen Nguyen, Anh Nguyen
- **项目页：** <https://aioznetwork.github.io/HumiMimic/>（2026-11-03 访问失败）
- **官方仓库：** <https://github.com/AIOZNetwork/HumiMimic>（main 分支为占位 README，2026-11-03）
- **入库日期：** 2026-11-02；更新：2026-11-03

- **通读：** 已完成
- **核对范围：** [arXiv v3 固定全文](https://arxiv.org/pdf/2610.36615v3)；9 页，第 I–V 节、图 1–8、表 I–V 与参考文献；无附录。
- **PDF SHA-256：** `c4abe5a3c05007920820be72851eeaca5659c162cc7cdafd72c10935ef3f4dab`

## 原文复核与适用边界

- 第 III 节区分视频清洗和人体重建、成对动作迁移、后优化三个阶段；目标跨机器人为 Unitree R1 Edu、HighTorque Mini-hi。
- 第 IV 节分别报告离线数据/动作指标、双机器人仿真平衡和单台 R1 Edu 真机上的两段预定义轨迹；后者没有伙伴实时运动条件或统计成功率。
- arXiv v3 声明未来发布代码与数据；既存官方项目仓库核对为占位，本次站点未读通，不能宣称当前开放或永久不可用。

## 原文要点

1. HumiTransfer 从双人视频重建三维动作，用交互关系和关节权重迁移到人形机器人，并进行平衡与碰撞相关后优化。
2. HumiMimic 从 1,200 段视频产生约 50 万帧，支持 Unitree R1 Edu 与 HighTorque Mini-hi。
3. 实验包括足地一致性、重定向、交互动作生成、仿真平衡与 R1 Edu 真机演示。真机主要使用预定义动作序列，尚未明确根据伙伴动作实时适配。
4. 论文表示代码和数据将公开；项目主页无法访问，实际发布状态待核对，仓库目前无可运行实现。

## 对 wiki 的映射

- [HumiMimic 实体页](../../wiki/entities/paper-humimic-human-humanoid-interaction-video.md)
