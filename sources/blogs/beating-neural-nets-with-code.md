# Beating Neural Nets with Code

- **类型：** 作者个人博客（非同行评审论文）
- **作者：** Jiayi Weng（署名为 Weng, Jiayi）
- **发布：** 2026-12-24；12-28 新增落笔自由转笔段
- **原文：** <https://trinkle23897.github.io/beating-neural-nets/>
- **英文/中文及 A.1–A.7 复现附录：** 原文页语言切换
- **源码：** <https://github.com/Trinkle23897/beating-neural-nets>（固定 [e474aa9](https://github.com/Trinkle23897/beating-neural-nets/tree/e474aa969ba603e232554e2f2ac97b1f5824fb5d)）
- **核验日期：** 2026-12-29
- **核对范围：** HTTP 获取官方原页，英文正文从 HL、证据、AGI/机器人/RSI 讨论、免责声明至全部 A.1–A.7 复现附录；核对表格、指标、12-28 插入案例及中文版本结构；代码文档、公开数据和选定实现另见仓库归档。未批量下载所有媒体或大型权重。
- **通读：** 已完成

## 作者实证与解释

- 开发端利用前沿神经编码模型进行程序搜索；部署端以固定程序、统计特征或自对弈拟合参数执行。对 Atari/MuJoCo 不应笼统称无梯度开发，EnvPool 官方明确采用过离线策略梯度等优化。
- 104 Atari（灰度）、8 Raw 每种31开局共3,472个；共同57游戏相对旧结果53/2/2，相对 Agent57 19/1/37，条件不齐。256相同 seed ×11 MuJoCo，HL 对 SAC/TQC 7/1/3；任务复用特定调参种子及小差异不支持统计普胜。
- ImageNet 6.3：九档尺度、992×241 Fisher、正则线性解、top25 二次得分，32,997/50,000 top1，41,948/50,000 top5，H200 p95 20.77ms；四个外部任务落后同数据 CNN。6.3 在单独 V2 top1 为52.12%，不能和主验证集合并。
- Go 36,000 self-play、300轮；限定对手 384/512、279/512、64/512，非通用棋力/顶级引擎水平。CIFAR 72.07% 1.62MB、79.66% 79.93MB；后者须存训练图片，测试峰值 RAM 41.2GiB。
- Unitree 12-28 自由落笔任务：365B、22×8姿态、一次6维观测、50Hz控制/200Hz物理；作者 GPU 1024 次名义 913/1024、粗笔原869/1024、调整923/1024，原神经追踪器71/1024（原训练任务不同）。1.3s仅是依原笔8s仿真轨迹修改目标，不代表整个策略的设计/开发时间。
- 正文中未来机器人在线编写控制器、Heuristic AGI 和 RSI 的陈述均为假设，未证明可在线可靠部署或实现 AGI。

## 对 wiki 的映射

- [Beating Neural Nets with Code](../../wiki/entities/beating-neural-nets-with-code.md)
- [源码、记录及独立核验](../repos/beating-neural-nets.md)
