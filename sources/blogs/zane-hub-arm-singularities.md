# 机械臂伸直为什么会抖？｜Why Does a Robot Arm Jitter Near Full Extension?

- **类型：** 技术博文（作者原文）
- **作者：** Zane Hub（公众号署名）
- **发布时间：** 2026-12-05 08:00（原文页面展示时间）
- **原文：** [微信原发](https://mp.weixin.qq.com/s/u9Kw0w8P1QBQczTMJ_9o8A)
- **阅读入口：** [ReadGZH 全文提取](https://api.readgzh.site/rd?s=u9Kw0w8P1QBQczTMJ_9o8A)，原发地址从提取正文末尾核对
- **核对范围：** 全文七节，包括现象、SVD、两杆类比、工业臂例子、故障链、工程对策和小结；对照教材、算法原文、厂商教程与操作手册
- **通读：** 已完成
- **映射：** [逆运动学](../../wiki/formalizations/inverse-kinematics.md)
- **代码：** 作者未在文章中提供可运行实现；不适用源码时序图

## 内容与独立核对

- 原文有价值的工程线索是把任务速度、关节速度限幅、分支跳变和 TCP 路径误差放在同一时间轴看，而不是仅调伺服参数。抖振还可能来自机械、电气或跟踪问题，不能据症状单独归因。
- 原文在平面两杆例子里把退化方向写反；对于只跟踪位置的伸直 2R，沿两杆方向的瞬时速度无法产生，垂直于两杆的切向仍可达。教材 [Modern Robotics §5.3](https://modernrobotics.northwestern.edu/nu-gm-book-resource/5-3-singularities/) 的伸展平面例子与雅可比解析推导一致。六轴某类特定几何也不应直接套用成所有机型的模板。
- 用 [Buss 的逆运动学原文 §5–6](https://mathweb.ucsd.edu/~sbuss/ResearchWeb/ikmethods/) 区分伪逆的高增益与阻尼后的近似跟踪。阻尼不等于各轴约束，也不恢复失去的可达方向；原文内的条件数示例量级不作为阈值。
- [Mecademic 的 Ilian Bonev 教程](https://mecademic.com/insights/academic-tutorials/what-are-singularities-6-axis-robot-arm/) 和 [Meca500 2026.B 手册](https://resources.mecademic.com/en/doc/MC-UM-MECA500/2026.B/manual/operating-the-robot-system.html) 说明同一型号也要区分能否跨越何种奇异及采用什么指令。不将原文列举的其他厂商参数直接当通用设置。
