# DreamerV3 · Mastering Diverse Domains through World Models

- **作者：** Danijar Hafner、Jurgis Pasukonis、Jimmy Ba、Timothy Lillicrap。
- **一手来源：** [arXiv:2301.04104v2](https://arxiv.org/abs/2301.04104v2)（2024-04-17，40页）；[作者项目页](https://danijar.com/dreamer3) 指向 Nature 正式版 Mastering diverse control tasks through world models；[作者公开复现代码](https://github.com/danijar/dreamerv3)。
- **PDF SHA-256：** `d0385798e8bada8e81b915c1743be81d9ce8776f12ed937e09351995e099ce37`
- **核对范围：** v2 正文（Introduction、Learning algorithm、Results、Previous work、Conclusion）、Methods（Baselines、Implementation、Benchmarks、Model sizes、前代差异、Hyperparameters、Minecraft），补充图表（Fig7–18、Tables5–13）和参考文献。Nature 正式版由作者项目页核实身份，未将其独立补充材料等同于 v2。源码已有官方公开 JAX 复现核对档案；本次未重训、未真机验证。
- **通读：** 已完成
- **关联节点：** [原有 DreamerV3 统一页](../../wiki/entities/paper-shenlan-wm-13-dreamerv3.md)

## 原文要点
世界模型的递归状态 h 与 categorical z 预测 reward、continue 和观测重建。损失 pred/dyn/rep 1:1:0.1、1 free nat、1% uniform mixture。Critic 用 symexp twohot 学 lambda return，replay critic loss 0.3；Actor REINFORCE 用 EMA 5–95 百分位 return 差且下限1的归一化与固定熵 3e-4。方法表4 中 H=15，lambda=.95，discount horizon333。表2 的 GPU 和环境数据预算因 domain 不同；固定同组算法超参不代表所有任务共享一份权重，更不等于单一模型同时适应所有任务。

Minecraft 20Hz、64×64 RGB + inventory 等状态、抽象合成动作，最大 episode 36k steps；10 seeds 均在 100M steps 内获钻石，表5 Dreamer return 9.1、IMPALA 7.1、Rainbow 6.3、PPO 5.1。表2 Minecraft 单 A100 每个 agent 8.9 GPU-days、200M 模型；视觉/本体控制可用12M 版本。图6 消融与模型规模/回放比对收益仅适用于作者比较条件。B Suite 深海探索仍近零，不能宣称所有任务都最好。
