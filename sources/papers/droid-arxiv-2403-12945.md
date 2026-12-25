# DROID: A Large-Scale In-The-Wild Robot Manipulation Dataset

- **论文：** [RSS 2024 正式 PDF](https://www.roboticsproceedings.org/rss20/p120.pdf)；[arXiv:2403.12945](https://arxiv.org/abs/2403.12945)
- **作者：** Alexander Khazatsky、Karl Pertsch 等 DROID Dataset Team
- **机构：** 斯坦福大学、加州大学伯克利分校、丰田研究院等跨机构协作
- **项目页：** <https://droid-dataset.github.io/>
- **代码：** <https://github.com/droid-dataset/droid>；<https://github.com/droid-dataset/droid_policy_learning>
- **数据：** `gs://gresearch/robotics/droid`；100轨迹 RLDS 小样例 `gs://gresearch/robotics/droid_100`
- **修订标定与语言标注：** <https://huggingface.co/KarlP/droid>
- **通读：** 已完成
- **核对范围：** RSS 正式13页正文§I–VI、图1–10、表I和参考文献；arXiv 26页扩展原文中附录 A–G、Table II、Fig.11–20（包括离线几何标定、评测与共训实际使用的数据子集、数据字段）。官方项目、两份 README、固定代码树、RobotEnv、采集入口、writer 及 RLDS train.py 关键函数。未下载或运行全量数据/权重、未向真机下发动作。
- **核验日期：** 2026-12-25

## 原文读法
RSS 正式版和当前 arXiv PDF 均写 86 任务动词（早期摘要曾写 84）；76k 成功约350h、16k失败另存、564 场景、52 建筑、18台同构 Franka 平台、13机构、50采集者。附录 F-B 明确核心共训实验实际使用首40k已有语言标注的成功轨迹，不宜简写成全部76k。OXE 对照约400k、Octo子集剔除 Language Table。附录G新增自动标定的数万条记录不是564个去重物理场景，也不是新增数据采集。

## 实现范围
- [硬件采集固定提交 33ae6a67274f36d2e29525b86f23a56616ef43a7](https://github.com/droid-dataset/droid/tree/33ae6a67274f36d2e29525b86f23a56616ef43a7)；RobotEnv 15Hz，关节空间8D、笛卡尔空间7D（含夹爪），真实设备控制须有授权与安全检查。
- [学习固定提交 9a29c832b4c81bf38401111f5e4cdddaca217581](https://github.com/droid-dataset/droid_policy_learning/tree/9a29c832b4c81bf38401111f5e4cdddaca217581)，MIT。train.py 对 DROID 过滤失败，RLDS 构造混合采样与归一化、丢弃无语言轨迹，映射到 robomimic；TorchRLDSDataset → DataLoader → algo_factory → run_epoch。README 指向 Octo 固定依赖，1.7TB 全量 RLDS 与约2GB/100条原型样例，数据 CC-BY 4.0 是论文对数据的声明，不等于所有源码/依赖同许可。硬件仓根目录未见独立 LICENSE 文件，不从学习仓许可推断。
- [DROID 论文节点](../../wiki/entities/paper-rcl-ref-aa9c28fbf4242ea03696-droid-a-large-scale-in-the-wild-robot-manipulati.md)
