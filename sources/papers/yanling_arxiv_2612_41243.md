# YanLing: Contact-Centric Humanoid Skill Learning from Language and Human Demonstrations

- **类型：** paper
- **原文：** https://arxiv.org/abs/2612.41243
- **全文：** https://arxiv.org/html/2612.41243v1
- **项目：** https://forgeai-robotics.github.io/YanLing/
- **代码：** https://github.com/ForgeAI-Robotics/YanLing
- **核对范围：** v1 HTML 正文 §§1–7、附录 A–E（A1–2、B1–3、C1–3、D1–4、E）、算法1、Table1–26及图注全部正文及公式；项目页与源码核心路线，未逐帧观看全部视频。
- **通读：** 已完成
- **映射：** [YanLing](../../wiki/entities/paper-yanling.md)
- **入库日期：** 2026-12-26

## 阅读归档

§3 接触记录 c=(effector,link,interval,anchor,confidence)，anchor随对象位姿变换；重定向以UMR+六O6独立drive及机械耦合，局部间隙只在active window惩罚、贯穿全程检查；ZMP/capture point与摩擦锥负载。Appendix A检索加权.55/.20/.15/.10，缺评分人工描述关键词fallback、仅唯一正match；FingerNet 100距离输入、4层4头512、15关节6D/30样本；展示释放用端点插值而非直接diffusion sample。B过滤confidence≥.7/≥.2秒、支撑估计而非测量；GRAB已知camera/mask/mesh，从同候选库排序；L2接触&位置检查，free object禁止weld和state writes，与后续特定paired任务规则不同。固定源时钟对比手指及支持校正，jug峰贯穿20.20→3.05mm；支撑通过不保证所有foot sliding减少。共同可行169，配对检验未校正且共享participants/objects。

C 400布局每源100，0–5/5–15/15–30cm对应yaw5/15/30°；21初始不合格仍分母；14265筛选1506完整评估。325独立自由基座回放41targets 50Hz、10 substeps，p95峰值torso tilt23°、leg高频0.61°RMS。24 approach edits只是参考。bag27/31/button55/63包括所有nominal及9/12 layout训练；另guided support示例不等于自由基座。D 51 refs，从17168→28563帧@50Hz，seed0；pedal4096×24000=98.304M transitions 3.71h；disposal2048×24000=49.152M 5.61h；9584 actor更新、batch2048、8/32 horizon、lr5e-5/2e-4；固定预算投纸3/51。另一路21000起点和6.144M continuation0.96h，选22500时35/51，最终27/51，不能称固定预算泛化。回放4cm四方向峰值1rad阈值200/204对44/204，0.65阈值204/204对201/204；观测新鲜度改变结果。阻塞盖无interlock51开手，开启0；当前角35 joint，延迟+interlock31；reset不注册0，注册26、加随机化外推19；支撑/释放时间和条件必须看原定义。

E 真实G1 6/10冰箱、4/10罐、7/10投纸；marker IPPE、深度差≤6cm、铰链非轴成分≤.2rad、paper≥9深度像素、同步≤50ms。514回调中504复用至少一组测量；控制median19.95ms，箱位置median391 p95 4240ms、朝向290/4240、踏板178/457、lid189/546、surface206/836。图1/14片段不属计分，作者未记录每次checkpoint IDs。无真机新权重公开。表1等按不同硬件、独立策略区分。
