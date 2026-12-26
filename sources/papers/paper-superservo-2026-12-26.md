# SuperServo：精确 System 0 如何赋能 System 2

- **类型：** paper
- **入库日期：** 2026-12-26
- **项目页：** https://jiajindou.com/precise-control/
- **代码：** https://github.com/JIAjindou/SuperServo
- **论文：** https://arxiv.org/abs/2612.28275 · [PDF](https://arxiv.org/pdf/2612.28275)
- **核对范围：** arXiv v2（12-21）实际 12 页，§1–7、引用、公式(1)–(5)、表1和图1–11图注全文；原作者项目页、固定提交 db589ce23d7b03b8a51cc3a49e7e085cb3441b8e README、docs/reproduction.md、panda/README.md、panda/sensors/{route,servo,live,observer}.py 与 LICENSE；未运行模型及全仿真。
- **通读：** 已完成
- **知识页：** [独立详情节点](../../wiki/entities/paper-superservo.md)

## 原文核对与证据

Jindou Jia、Tuo An、Kuangji Zuo、Zhuoyuan Yu 等，NTU。论文 §3 用分段五次多项式、通过点处速度与加速度连续、停止点速度加速度为零，固定段长的平方 jerk 积分转为最小二乘；在线编辑保留当前段剩余时间及切换时参考状态。任务空间 p/v/a 经 IK、Jacobian 与导数转换关节参考；计算力矩和非线性扰动观测器使用饱和后命令估计残差。

§4–5 同路径控制比较与不同 GUI 端到端分开：摆块 78.58→19.85 s、39/46 次提交→1 次含16路点、27停→2停；固定轨迹10N横推 CTC RMSE 2.054→0.129 mm（94%）；PD 22.48→15.29s（三次每组）；0.1 mm 双销孔仅 SS 双销到16mm，八角销 layout 4 全失败，layout 6 SS 独失败。实时升降门四次均接触，0.08× 四次通过，传送带0.25×；实时动态成功未证实。v2 §6 新增实体 R1 Lite 六类展示，但其 System 0 是 PD+速度前馈，不是仿真 CTC+NDO。

源码：panda/sensors/live.py Live.submit 校验并重规划后续，route.py optimize，servo.py Servo.command 使用 nominal 模型、编码器、IK、伪逆，observe 用限幅预测力矩。README 12-suite 是归档统计（12 个仿真任务），论文任务另有双 Panda 瓶盖实验。仓库 Apache-2.0，verify.py 是离线校验，不需要智能体或 API key；实时 Skydive 单独接入。不同接口的 97.4% JOG+PD 指标与论文同轨迹 94% 不混用。

## 对 wiki 的映射

- [独立项目页](../../wiki/entities/paper-superservo.md)：SuperServo 将视觉智能体发出的带时间戳三维路点转为平滑参考，由 500 Hz 低层控制器补偿干扰并进行轨迹跟踪。
- [源码归档](../../sources/repos/paper-superservo-2026-12-26.md)
