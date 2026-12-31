# FlashMimic: Fast and Precise General Humanoid Motion Tracking with Model-Free RL

- **论文：** <https://arxiv.org/abs/2612.45543v1>（2026-12-28）；[PDF](https://arxiv.org/pdf/2612.45543v1)
- **作者：** Zhanxiang Cao、Simiao Wang、Mingrui Yu 等 20 人；Yue Gao 通讯作者
- **机构：** 上海交通大学、上海创智学院、清华大学 AIR、加州大学伯克利分校、浙江大学、北京航空航天大学、Northeastern University（原文未标城市）、同济大学、复旦大学、Lenovo Research、Motphys、清华大学
- **项目：** <https://flashmimic.github.io/>；**代码：** <https://github.com/caozx1110/FlashMimic>；**权重：** <https://huggingface.co/caozx1110/FlashMimic>
- **核对范围：** PDF 35 页正文 §1–5、图表 1–17、算法 1、附录 A–H（控制/观测布局、奖励、压力测试、PD 对齐、OOD、GPU、可选紧凑 replay 与总表）；参考文献用于定位，未逐篇另行通读。
- **通读：** 已完成

## 关键原文结论与边界

- §3、A–C：离策略 FlashSAC 直接在刚体 MuJoCo Warp 仿真取样；零 BN 的样本独立 ResRMS actor，特权双 critic 每通道分布式 C51（201 atoms、3-step），根轨迹较长折扣，局部/足/正则短折扣；熵只计入 body/EE；宽窄核、原型难尾重采样、GPU PER、镜像、后期平滑；双流 CUDA graph 与锁页 UVA。默认 50 Hz actor，200 Hz physics，1,749D G1 actor、2,043D critic、29D residual output。Table 7 给出完整观测组。
- Table 1：单 H200 1.5 h 纯训练、n=3 EMA、129,430 清洗片段，Uni 99.97%、Strict 95.12%、局部8.34 mm、根漂移56.0 mm。PartyMimic 同 H200/1.5 h n=3 99.98% /95.00%/9.91/136.3。MimicNow clean RTX5090 15min n=3 99.98%/91.99%/21.52/81.0；FlashMimic 默认 H200 15min n=2 为99.88%/91.99%/10.13/85.6，不能混同官网另有极速预设。PD 对齐不消除 139/88 Nm 髋 pitch 权限差异；还存在根奖励、仿真器和硬件差异。
- Table 2/9：C6 一步 FIFO **20 ms**，官网/README 写 60 ms 但对应数字相同，保留冲突并以论文定义标注，不能断言该表验证 60 ms。另 Table 5 不可观测变扰动实验才是20–60ms。Ground-60 默认33.9% Uni，PartyMimic85.6%，世界模型在该设置起身仍占优；局部/漂移指标是有效前缀均值，不等于全任务成功。
- Table 3：无难尾采样 42 空翻 41→0，却可能提高普通 Strict；宽核单独使局部8.34→10.70 mm、LAFAN1 Strict557.3→511.3。6h 2 seeds 一次崩溃。
- Table 4–5：Terrain 75/76、38 场景用于退火选择非盲测；G1与25DoF T800各自从零训练不同权重。匹配同引擎30min平地 MF/WM 57.8/96.7 mm 漂移，n=2；同物理/奖励但学习器折扣、调参预算、真实环境步数不同，不是所有世界模型的全面判决。
- Table 6：Real另训练3h，单G1系绳平地10动作40/40，24500帧/490s，ONNX CPU 双线程平均2.65ms/p99 3.29/max9.50；后空翻视频未纳入遥测，非全库真机试验；名义PD力矩为估计值，无电流和外部位姿测量。
- Table 14–17：RTX5090 32GB 3.06h wall/3h train峰值27.1GiB，4090 24GB 1.57h/1.5h train峰19.24GiB。UVA减少的是动作库显存，不是全部GPU占用；可选紧凑 replay n=3 节省27.09GiB、critic UPS 1.187×但OOD退化，论文默认不变。

- [wiki 实体](../../wiki/entities/paper-flashmimic.md)
