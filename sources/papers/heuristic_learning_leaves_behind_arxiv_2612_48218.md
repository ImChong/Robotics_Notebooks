# What Heuristic Learning Leaves Behind

- **类型：** paper
- **作者：** Shuaizhi Cheng, Huawei Zhang, Jiayi Du, Siyuan Li
- **机构：** 哈尔滨工业大学、华威大学、Stanford Online High School、哈尔滨工业大学（深圳），分别对应四位作者；Stanford Online High School 不等同于斯坦福大学研究团队。
- **原文：** [arXiv:2612.48218v1](https://arxiv.org/abs/2612.48218v1) · [49 页 PDF](https://arxiv.org/pdf/2612.48218v1)
- **日期：** 2026-12-30 提交，封面日期 2026-12-31；2027-01-02 核对。
- **通读：** 已完成
- **核对范围：** v1 正文 §1–8、Impact/AI Disclosure、附录 A–Z、图表与实验条件（49 页文本提取；未逐一追读引用文献）。PDF SHA256 `84cffdd86fc49b9deec9350fcdad136ef5c8680daf951df96a6cdcaa3265e68b`。核对官方 README、实验索引、FetchSlide 部署入口与离线复算脚本；未重新执行全部仿真、编码智能体实验或训练。
- **代码与实验数据：** [作者仓库](https://github.com/koriyoshi2041/heuristic-learning-experiments) · [实验索引](https://github.com/koriyoshi2041/heuristic-learning-experiments/blob/1eee18e784b768a96a762386da5f245502f4fa72/EXPERIMENTS.md)；MIT，第三方资源单独授权。
- **对应节点：** [Heuristic Learning 遗产](../../wiki/entities/paper-heuristic-learning-leaves-behind.md)

## 原文证据索引

- §2、图2–3、附录 Q/U：89 条开发长斜向推球，原始 27、放宽末次修正 30、减轻首击 89；独立编码提交 18 个，三种反馈各六个，两轮修改，240 个新场景和 72 个原条件场景；两项计划对比 Holm 校正 p=0.0625。
- §3、附录 A–D/V/W：交换历史记录保留单输入边际分布但改变共变结构；匹配分组有效、错误分组会负迁移；FetchPush 旋转 45° 后旧规则答案失效但可保留分组，简单反转在该特殊几何更好。
- §4、附录 H–L/X：两次未命中仍有信息、接触信号因果混淆、主动探测、ARC 中间图校验。转笔 560 ms 选择器是含 32 个 ReLU 隐藏单元的分类器，并非全实验不用神经网络。机器人实验全部仿真。
- §5、附录 E–G/O/V/W：删除记忆、匹配动作频率、再分组与主动检查；最后一帧交接成功率与目标内累计步数有冲突。
- §6、附录 H/I/X/Y：探索占用任务预算，固定 H 时比较净交付；两次探测的收益随任务数改变，在线执行中的反馈可节省专门探测。
- §7–8、附录 P/R/S/T/Z：以不变测试和留出样本验证修订；在 93 个普通起点命令完全一致的条件下，5 种扰动中保留四项修正 387/465、全部删除 123/465；不能只用正常条件回归测试。数据/模型/代码作者成本没有完整计价。

以作者归档为证据，不把离线记录重算称为独立物理复现。
