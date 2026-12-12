# Stack of Tasks：Mansard 等（ICAR 2009）

- **论文：** A Versatile Generalized Inverted Kinematics Implementation for Collaborative Working Humanoid Robots: The Stack of Tasks
- **作者：** Nicolas Mansard、Olivier Stasse、Paul Evrard、Abderrahmane Kheddar
- **官方书目：** [SoT 维护文档](https://stack-of-tasks.github.io/sot-doc/doxygen/HEAD/z_citing_the_robot.html)
- **原文版本：** HAL lirmm-00796736 v1（2013-03-04 存档，会议 2009）；[作者原稿镜像](https://citeseerx.ist.psu.edu/document?doi=c8de222391ac19158593cf9056801f7bfb59484d&repid=rep1&type=pdf#page=1)。
- **核对范围：** 通过全文的文档提取核对 §I–V、式 (1)–(14)、图 1–4 的文字与图注、致谢及参考文献。HAL 当前直接页面返回验证，所用镜像保留作者原稿 HAL 页眉；无独立原始二进制哈希记录。
- **通读：** 已完成
- **核心机制：** §II 以已解任务雅可比的零空间保持优先级。§III 的有类型信号与脚本负责图和任务切换。§IV-C 的力传感输入通过虚拟质量、阻尼和加权伪逆形成柔顺任务，不是对一般动力学接触约束做 QP。
- **计时范围：** §III-A OpenHRP 插件示例每 5 ms 拉取指令；§IV-D 约 300 ns 是本地图结构开销，约 3 ms 是 HRP-2 遥操作示例控制律计算时间。
- **源码核对：** [stack-of-tasks/sot-core](https://github.com/stack-of-tasks/sot-core/tree/1c36e63ba258b948761cac6564b995bbfbe2f3c6)（BSD-2-Clause）是现行核心仓库，不等于论文时期可复现实验快照。核对 `src/sot/sot.cpp` 的 `controlSOUT`、`push`、`computeControlLaw`、`updateControl` 与任务雅可比信号路径，以及仓库许可证；未构建或运行。
