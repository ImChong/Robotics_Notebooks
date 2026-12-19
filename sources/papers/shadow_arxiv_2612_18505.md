# SHADOW：用地形与接触梯度引导通用人形控制

- **标题：** SHADOW: Steering Generalist Humanoid Control through Terrain and Contact Gradients
- **作者：** Haitong He、Hairuo Wei、Xinrong Yang、Zikang Zhu、Yangsheng Ye、Qun Wang、Kecheng Qin、Zike Yan、Zhongyu Li
- **机构：** Hong Kong Embodied AI Lab、武汉大学、香港中文大学、SEER Robotics
- **原始链接：** <https://arxiv.org/abs/2612.18505v1>
- **PDF：** <https://arxiv.org/pdf/2612.18505v1>
- **HTML：** <https://arxiv.org/html/2612.18505v1>
- **发表日期：** 2026-12-11（arXiv v1 提交）
- **入库日期：** 2026-12-15
- **通读：** 已完成
- **核对范围：** 摘要及正文方法、评测、消融；附录训练与对照协议、地形和相机参数、成功阈值变化。

## 证据定位

- §III 与图 2：训练中分别使用解析连杆梯度、承重概率和保留前向值的落脚代理梯度；DAgger 与微调之后，只部署深度学生。
- §IV-A 与图 6(a)–(g)：同一 50 Hz 深度学生跟踪预录或实时参考；(a) 行经台阶、平台及坡道，(b) 楼梯上摔倒再起身，(c)/(e) 平台侧空翻及前滚，(f) 遥操取箱后转身投入收纳箱。各为作者演示，不是同一项负重越障测试，也不是自主规划或额定载荷的验证。
- §IV-B–F：MuJoCo 中按相同地形、起始朝向、参考窗口等条件配对；跟踪与推扰恢复的判定不同。
- §IV-G/H 与表 VI–VIII：独立重训的教师消融不等于在固定世界模型里只切掉反传路径的干预。
- 截至入库未核实到公开实现或权重；未运行实验。[Wiki 节点](../../wiki/entities/paper-shadow-humanoid-control.md)
