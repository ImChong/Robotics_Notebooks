# BEHAVIOR Humanoid

- **类型：** paper
- **作者：** Pengyu Mo、Po-Yun Cheng、Chao-Chin Cheng、Yu-Wei Lin、Junying Wang、Evans Han、Peter Xu、Shaofeng Yin、Yue Wang、Ruohan Zhang、C. Karen Liu、Yanjie Ze、Jiajun Wu
- **机构：** 斯坦福大学、南加州大学、西北大学
- **原文：** <https://arxiv.org/abs/2612.44088v1> · <https://arxiv.org/pdf/2612.44088v1> · <https://arxiv.org/html/2612.44088v1>
- **版本：** v1，2026-12-28，60 页，PDF 46,824,667 bytes
- **项目：** <https://behavior-humanoid.stanford.edu/>
- **核对范围：** PDF/HTML 正文 §1–5、图表 1–17、Table 1–15、附录 1–8（场景、资产、50 个任务逐步清单及随机化、词汇、交互机制、两个完整 BHDDL 示例、训练配置及分任务表）；未逐图观看视频或追溯全部参考文献。
- **通读：** 已完成
- **入库日期：** 2026-12-30

## 核心摘录

1. §§3.1–3.2：G1 的 SONIC 64D motion token 加 16D 手和颈动作，48D policy state，物理 1 kHz / 控制 50 Hz；PICO 100 Hz。10,000 条成功示范，不代表全部遥操作试验成功。对 wiki 的映射：[接口及流程](../../wiki/entities/paper-behavior-humanoid.md).
2. §§3.3–3.5、附录 4–6：BHDDL 支持初态逻辑随机化、关联选择、按顺序累计阶段，短事件在 1 kHz 捕获，多数谓词保持 0.2 s。Problem 0 为训练及同分布评估，Problem 1 留出新纹理及光照等，未发布。对 wiki 的映射：[核心机制](../../wiki/entities/paper-behavior-humanoid.md).
3. Table2、3、15：三场景 30 任务、各 20 次，XR1 32.2% / 56.2% 进度；π0.5 26.7% / 50.3%，ACT 12.8%、GR00T 11.8%。15任务配对范围四模型多任务训练均平均提高，XR1 14.3→33.3、π0.5 16.3→31.7%。数据与预算共同变化；同一 20 次评价用于挑检查点。对 wiki 的映射：[实验与边界](../../wiki/entities/paper-behavior-humanoid.md).
4. Table4–6：vanilla2/60、RAX5/60；留出条件七任务表现显著下降，实际三项物理 G1 实验只有篮筐抓放成功，两模型分别3/10、2/10，真实抓握力矩约仿真四分之一。三指手开闭限制、固定 SONIC 执行瓶颈和简化物理为论文局限。对 wiki 的映射：[结论](../../wiki/entities/paper-behavior-humanoid.md).
