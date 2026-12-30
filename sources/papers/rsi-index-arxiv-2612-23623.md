# RSI-Index: Large-Scale Evaluation Infrastructure for Recursive Self-Improvement

- **原文：** <https://arxiv.org/pdf/2612.23623v1>（2026-12-15）
- **作者：** Kaizhi Xu、Xiaohan Wang、Yuliang Zhang、Yunzhe Liu、Miao Su、Jinyan Su、Guijia Zhang、Chad Shi、Jiabin Tang
- **机构：** Novix Lab、香港大学、香港中文大学、中南大学、中国科学院计算技术研究所、中国科学院大学、康奈尔大学、香港科技大学
- **项目：** <https://rsi-index.sh/>
- **代码：** <https://github.com/Novix-Lab/RSI-Index>
- **通读：** 已完成
- **核对范围：** 42页 arXiv v1（2,203,678字节），正文、图1–7、公式1–8、版本附录A、13基准附录B、成本附录C、表1–17、参考文献；没有逐条打开参考文献，未运行原评测。
- **入库日期：** 2026-12-30

## 方法

104项任务五类：一般任务20、工程16、科学25、AI研究18、AI基础设施25。Harbor task package、task-specific 镜像、独立运行时 overlay、Novixlet/Nomad CPU/GPU调度隔离工作区、冻结最终产物交新容器密封验证。每任务原生反馈和最终验证区分。二值/有界值直接、百分制/100、损失 cohort min/max（相同取0.5）、speedup log(1+x)/log(1+u)（u=0取0）、NatureBench方向相对差 g 的 softsign τ=.1（g=±.1映射.25/.75）、Frontier-Eng奖牌1/.67/.33/0。难度按预先序数排名并列取均值，d=(kmax−k)/(kmax−kmin)，w=R^d/sum，R1.61。不同基准等权13分之一，非按任务数。大版本变更任务/标尺须重评；v1.x固定端点，预算补实验出界损失裁剪并说明。

## 结果与限制

主评测728格每一格1次，研究限额合计3804.5小时，CPU 378格、GPU 350格（1989 GPU小时预算），实际2340.3小时、API 14198.8美元。Opus/Sonnet 60.89/60.75，Astra/Sol 52.83/52.13，Kimi48.26、Qwen47.65、DeepSeek47.00。模型和harness混杂，最高推理effort请求非统一真实算力。R1–4扫描301点，20/21模型对稳定，Astra/Sol R≈2.3361交叉。30%→100%时间四基准总体+2.58；OPT预测 high→max −3.0，排除自动调节的Kimi−1.26。盲验隔离 ASI 明确访问参考答案从9/10到0/70（不同队列），不能证明全形式防作弊。RSI-Exam任务标记违规奖励仍计，Sonnet DiscoveryWorld 0.6354若设0，43→35.39低于Opus39.33，整体排序保持。四足步态 Sol 0.8674m/s vs其余约.02或不合格；本任务是工程优化，不是真机。交叉熵kernel同得1分而4.07 vs1.98倍；FlashInfer 4185×是特定Python基线不是统一最快kernel对比。NatureBench49格仅2正差，未达到+0.1。高分不能证明提升持续到下一代。

- [源码归档](../repos/rsi-index.md)
- [项目页核查](../sites/rsi-index-project.md)
