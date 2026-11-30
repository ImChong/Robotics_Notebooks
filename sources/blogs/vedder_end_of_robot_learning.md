# The End of Robot Learning and The Last Research Agenda

- **作者：** Kyle Vedder（作者站点 HTML 元数据）
- **原文：** https://vedder.io/misc/end_of_robot_learning.html
- **类型：** 作者研究观点文章，非同行评议论文或新实验报告
- **核对日期：** 2026-11-30
- **核对范围：** 作者站点 HTML 全文、图注、FAQ、参考文献表与脚注；对照其引述的 Google cornhole 演示、RialTo 与 Sim-and-Real Co-Training 的原始项目资料。站点正文未标注精确发布日期；不使用嵌入帖文日期代替博文日期。
- **通读：** 已完成

## 原文线索

- **语言模型类比：** 作者以噪声数据模仿、精选示范训练和可验证结果的强化学习三个阶段解释训练栈演进。机器人缺少同规模、带可用交互信息的数据来源，示范及人工纠错的扩展成本更高。
- **探索与信用分配：** 暖启动与课程先提高非零成功样本的概率；作者用 Dr. GRPO 风格组内对照讲解轨迹级结果如何生成训练信号，并认为稀疏回报与大量同条件重试不适合直接搬到难复位的真机任务。
- **三条路径：** 真机 RL、学习型模拟器和传统物理模拟器。作者偏好真实数据驱动场景重建或校准，借助编程智能体改善传统仿真，再在仿真完成 RL 后训练并回真机评估。
- **证据层级：** 1X 视频示例是接触时序的个案；Google 报告的是内部投掷演示；RialTo 与联合训练研究是不同机制的实证案例。匿名段落、谁将获胜、行业终局和时间表是作者判断，不用作可核验实证。
- **复现边界：** 博文未发布专用实验、检查点或可运行实现；引用项目分别核对，不混为本篇交付。

## 原始引述入口

- [Google：Gemini 4 Argon 发布文章](https://blog.google/innovation-and-ai/models-and-research/gemini-models/introducing-gemini-4-argon/)：原文脚注 6，引述 Apptronik Apollo 的 cornhole 内部试验。
- [RialTo 项目](https://real-to-sim-to-real.github.io/RialTo/)：原文参考文献 46；以真机场景和示范构建孪生，在仿真增强策略鲁棒性。
- [Sim-and-Real Co-Training 项目](https://co-training.github.io/)：原文参考文献 47；合并真机与模拟示范的证据，不是同一 RL 后训练实验。
