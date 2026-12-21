# The Bitter Lesson of Robotics Deployment · General Instinct

- **核对范围：** 通读 Guanming Wang 官方技术博客的 §1–5、参考文献、流程图、图 1–6 图注及可读图表标签；核对官方发布串正文及方法回复（X 原帖通过公开存档读取）。网页视频未能播放，不作独立动作验证。
- **通读：** 已完成
- **类型：** 官方技术博客 / 发布串
- **作者：** Guanming Wang
- **机构：** General Instinct
- **日期：** 博客标注 2026 年 12 月；发布串 2026-12-20 17:53 UTC（北京时间 12 月 21 日）
- **入库：** 2026-12-21
- **原文：** <https://general-instinct.com/blog/bitter-lesson-of-robotics-deployment>
- **官方发布：** <https://x.com/gen_instinct/status/2134708829808177540>（[可读存档](https://www.teapawt.org/gen_instinct/status/2134708829808177540)）
- **官方代码组织：** <https://github.com/General-Instinct>（公开项目 InstinctFlash、InstinctRazor 并非此流程的实现）

## 原文定位

- §1–2：分开处理外观和物理状态转移。双夹爪 UMI、视觉 SLAM 与 IMU 融合、双场景标签配准；工位外观与接触部件分别重建，再以留出的真机示范回放约束仿真修改。
- §2：独立对齐跟踪精度接近 KIWI；共用对齐下右手 ATE 由 6.92 mm 降到 5.83 mm。134 条真机 OpenArm 电机命令另用于关节拟合验证，不等同于手持示范。
- §3：并行仿真训练特权教师，用三相机渲染轨迹蒸馏视觉运动策略。咖啡任务结果仅在仿真报告。
- §4：双臂 OpenArm 拆解服务器，后训练前后各 50 次。平均无干预子任务完成比例由 12.8% 到 36.8%，不是整单成功率。
- §5：后训练扩展到 RUA 是后续方向。发布串提到来年面向终端客户与模型合作方推广，未列具体部署结果。

## 开放状态

截至入库日，博客和公开组织未列可运行的 UMI2Sim2Real 采集/验真/训练/部署源码、专用权重或评测原始数据。未找到该项目的独立论文或补充报告；不把旁引论文记为项目原文。

## 对 wiki 的映射

- [General Instinct UMI2Sim2Real](../../wiki/entities/general-instinct-umi2sim2real.md)
