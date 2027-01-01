# OpenMotion: Open Infrastructure for Building and Benchmarking Legged Controllers
- **类型：** paper
- **论文：** https://arxiv.org/abs/2612.47947v1 · https://arxiv.org/html/2612.47947v1
- **作者：** Philip Niu、Xiaofeng Han、Sylvie Pan、Yang Wang（通讯）
- **机构：** Fortune AI
- **日期：** 2026-12-25（报告）
- **核对范围：** v1 正文 §1–5、图1–16图注、表1–11、附录 A–B、参考文献226条；官网正文及代码固定提交的聚合脚本与控制合同核心、配置、CPU示例。未逐文件核读全部框架、GPU训练和外部资产。
- **通读：** 已完成

## 框架与协议

Zoo 34平台55方法（226参考；22编译模型含19有驱动+3无驱动，另12参考；3验证组件与7外部栈）；不把分类条目视为已实现。四类为模板/反馈、模型优化、奖励RL、模仿与世界模型。Infra 物理backend、调度session、语义bridge和adapter；命名关节严格映射、SI单位、姿态坐标变换、整数控制/物理比、typed torque/position/velocity/impedance，导出配置、模型、轨迹和哈希。三道门：静态登记、step0物理语义检查、运行回放比对。25注入故障全拒、5有效控制接受；Windows→Linux MuJoCo3.17.0 四bundle112数组96逐位相同、最大差5.70e-9（不能称跨所有平台绝对位等）。两连杆500步比对 CPU MuJoCo：Warp RMSE1.40e-6rad、Newton Featherstone .00323、semi-implicit1.661rad。

6任务、8双足9机器人策略对15配置、每配置300（6×50）合计4500，开发种子81001–81020，留出91001–91050。速度0.12√gH、距离kH、走廊半宽H（H名义躯干高），共同20秒而非相同无量纲时间。地形 flat 2H、8°坡5H、阶梯3.3H（四阶高.06H）、粗糙4.7H；启停5–9秒零速；脉冲质量归一。跌倒、越界即失败，速度、姿态、终态各条件须满足，upright单列。OL和CG只改外部航向/横向纠偏，底层平衡反馈均保留。T1 0→245/300，AGILE 212→216/300；G1 guided AGILE 216/300 vs Playground95/300但粗糙13/50 vs45/50。MicroDuck 300/300 upright而18/300 pass。CoT=正机械功积分/(mgd)，非电功耗；延迟为调用耗时不包含状态估计通信。

## G1 消融

13配置在各自任务而非同一任务比较四家族；BWC模板站3/3但脚抬起QP不可行（JVRC1宽脚参数）；OCS2 centroidal 80Hz vs WBC NMPC60Hz（模型与频率同时变），平地速度RMSE .162→.146m/s，CoT1.435→1.956，15N·s推力存活3/3→1/3，不能单独归因模型。PPO 2×2×2 ×3seed=24 runs，20M vs98.3M transitions，平地/混合×有无height map，每格验证挑一策略，40 test/格；20M 0/160 upright vs98.3M 148/160，flat blind37/40、.208m/s（flat height39/40、.295）。Ref 4096×24×1000=98,304,000步。

SuperMimic 8配置×3seed，2.56M真实仿真转移/单片段，策略想象 H=8/16/32，误差.151/.077/.038rad；动力学监督 Hwm=2/4/8对应.036/.038/.073rad，4-step推力更稳；history1→4 root drift .164→.055m（单因子）；uniform采样更低CoT，MaxCoord误差.033但+30% payload误差2.13×，GenCoord更稳。固定H32/Hwm4/history4/uniform/GenCoord配方第一片15/15、.036rad、.104m root drift、27W、CoT.407、CPU.660ms；第二片重新训练15/15、.068rad vs H8 5/15、.233rad。额外四片各独立重新训练5/5（转身、蹲伏、快走、慢跑），不是单一模型六动作零样本。所有结论来自仿真；硬件差异、完整外部数据和检查点未包含。
