# DexSkydive：通过曲线动态模型控制灵巧手：官方代码核验

- **类型：** repo
- **代码：** https://github.com/gulucaptain/DexSkydive
- **项目页：** https://gulucaptain.github.io/DexSkydive/
- **论文：** https://arxiv.org/abs/2612.30130
- **核对范围：** 固定版本、README、运行入口与下述核心模块的静态核查；未运行完整实验。
- **通读：** 已完成
- **知识页：** [详情](../../wiki/entities/paper-dexskydive.md)
- **论文字段与结果：** [原文归档](../papers/paper-dexskydive-2026-12-26.md)

Haoyu Zhao、Xudong Wang、Feibo Duan、Weiguang Zhao、Chen Gao、Jianshu Zhou、Shuicheng Yan，新加坡国立大学。Allegro 16关节姿态展示运动学；Wuji Hand2 20关节 MuJoCo 转笔，4物理步/20ms。文本编码器455179参数，23意图合成40000句，模型预测五类动作、速度、3个偏移、hold/once。230898参数运动场用25参考片段16102帧拟合，输出90维（关节20、笔轴6、21个连杆3D位置63、旋转角1）；117626参数风险头训练450仿真会话、50留出，全部500约5.1h。冻结5个 wuji-mjlab 残差策略，安全切换图加 shadow 预演和 watchdog 并行；预览10Hz，3秒曲线 rollout 0.2ms，不是完整物理预测。

表1 直接画曲线0/20，语义CDM 20/20；0.87/0.62s 模型操作延迟，50 Hz 本地环不等于 Skydive 50 Hz。40秒随机指令36/40持笔、35/40原片段；25 个片段单独回放23/25；文本全字段验证90.1%/测试73.6%，测试类别96.4%；3秒跨度总均方根0.144rad vs 学习头0.192。真实手仍未验证；类切换等安全节点0.3–4.6s。

官方 repo 树有 text_params.json、motion_field_b.json、curve.json、graph.json、5个 ONNX，Apache-2.0 自研代码/权重，Wuji等资产另许可。约175MB风险训练原日志未附但可重采。现行浏览器公开 GUI 是13个固定英文命令按钮，不是任意自由文本输入；README 与论文文字输入描述需区分。源代码 controller_core.createController、generator_core.createGenerator、executor_core 的仿真与 shadow 检查、textmodel.predict，web 的 sim_worker/shadow_worker。
