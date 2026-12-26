# WEDex-Harness 实际开源接口

- **类型：** repo
- **官方仓库：** <https://github.com/worldEngineDev/WEDex-Harness>
- **版本：** [e3291b7e418788849176f5ae981e43bd624fcba2](https://github.com/worldEngineDev/WEDex-Harness/tree/e3291b7e418788849176f5ae981e43bd624fcba2)，252文件树条目，package 0.1.0
- **许可证：** MIT；机器人网格、SAM2.1权重、Wuji SDK及第三方API独立条件
- **核验日期：** 2026-12-26
- **通读：** 已完成
- **核对范围：** README、LICENSE、pyproject、docs/harness/configuration/metrics、harness.v2.json、完整tasks/tasks.json及wuji2_postures.json、核心loop/context/工具schema校验、backend contract、手形插值及人审judgment_block；源码部分路径读取，未通读整个大型actions.py及所有驱动，未安装API/模拟器或执行硬件。源归档为代码边界核对，不是复现实验。
- **对应详情：** [WEDex](../../wiki/entities/paper-wedex.md)

## 真实入口与边界

- we_harness sim 为独立MuJoCo键盘交互例，默认scripted player不需模型API；真机需自备硬件驱动、控制器、手眼标定和独立安全保护；不是完整工作站交付。默认joint mode15工具，Cartesian少move_both和set_arm_joints。
- loop.Episode 先读取实际snapshot/相机，初次scan_scene，再provider.complete，整批校验 _invalid；最多6 calls、最多1真实运动，dry_run不算运动，done/give_up必须最后；任一格式错误全批跳过，3连续无效结束；_execute 当运动拒绝或未完成则跳过后续calls，记录trace、原始/附加图像和报告。时间限制未返回请求丢弃，已开始运动可结束。配置40分钟、6尝试、10分钟API trouble、3步一段、2次重启；代码Budget类默认30/60，但公开preset覆盖40/不限步数。
- context.EpisodeContext 段内append-only；跨段保留机械生成文本日志、memo2000字符及新图像，旧图像需recall，旧模型内部推理不跨段；稳定cache block保持日志前缀。无跨试验记忆。
- we_robot/hands/wuji2_postures.json 实际18条定义，pinch_pad hidden且offline，仅gripper接口；多指工具 PostureLibrary.names() 排除hidden，剩17；18共524双侧keyframes，README部分称18但代码与论文17一致；每关节20值，线性插值在检查过的参数范围，仍需驱动安全门。
- tasks/tasks.json 实际33条、19 core、139评分步骤、7类数量8/5/6/3/4/5/2。源码metrics.judgment_block 无人审或不完整step标记时step率undefined，独立于self-reported done；物理结果由label.json人审，脚本键盘接触评分与真机benchmark不同。
- 本地从固定源码提取原函数 validate/_check 和 judgment_block 做9个CPU合成断言（有效参数、缺必填/短向量/NaN/bool代数值/额外字段、完整步骤及未判定步骤/汇总计数）全通过。没有GPU、模型推理、完整仿真、实机实验，也未加载或上传运行数据。
