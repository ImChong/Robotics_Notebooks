# DexTutor: Coding Agents Are Scalable Teachers for Dexterous Visuomotor Policies

- **类型：** 官方技术博客（BibTeX @misc, Blog post, 2026），不是已经核实的独立 arXiv 论文。
- **原文 / 项目页：** https://dextutor.github.io/ （作者 [Sikai Li 主页](https://skevinci.github.io/) 链接）
- **作者：** Junyi Cao, Sikai Li（共同一作）, Jaehoon Choi, Sanghyun Son, Zu Wang, Zhenjia Xu, Tsun-Hsuan Wang, Yufei Wang, Yi-Ling Qiao, Mingyu Ding, Chuang Gan
- **机构：** 马萨诸塞大学阿默斯特分校、Genesis AI、北卡罗来纳大学教堂山分校；不是 MIT 主导论文。
- **核对范围：** 2026-12-27 访问完整博客正文、实验表、限制、引用及页面 JS 图表数据 `data/rl_curves.json`、`data/tasks.json`；交互查看器 `viewer/viewer.js`、config、marker 任务 manifest 与简化 program JSON。未观看全部视频，未复跑训练、真实机器人或完整浏览器查看器。
- **通读：** 已完成
- **开源：** 官方博客及演示前端/轨迹可读；没有找到独立 DexTutor 训练、教师完整生成源码、数据集或模型权重许可入口，不能将 Genesis 基础仿真器代码当作项目开源。演示程序 JSON 是简化说明而非可执行教师。

## 方法

输入一句任务指令，Scene Builder 从资产库构建 Genesis 仿真、生成初始布局（开发及留出布局）。Spec Writer 在解法出现前冻结可执行成功判据，并要求静止与空转反例失败。Solver 从模拟器特权位姿、速度、接触、力、网格或相机观测生成控制程序；另一个模型家族 Reviewer 审查不安全接触和投机，只有 Spec Writer 能修订争议判据（作者16次修订、14次更严）。教师用已通过判据的布局生成示范，学生为预训练 VLA 微调后 PPO 继续学习；学生输入单个 ego 相机、双腕相机、本体关节与文本目标，部署时不需要开发 Agent 或模拟器。失败诊断可改教师、示范或奖励。作者示例模型为 Claude Opus 5.5 / GPT-6.2-Astra，2或4小时会话约6或14美元，仅作者预算，非通用成本。抓取通过每指接触点法向、IK和力确认；视频可作为定性提示而非几何测量。

## 结果与独立核查

- 66个任务中 both38、agent-only20、teleop-only2、neither6，至少一次成功覆盖58/66 vs40/66（不是独立回合成功率）。盲审58条通过轨迹，双人一致确认52、否决2、分歧4。严格要求10个留出布局至少9成功的程序27个。遥操作每示范约1.8操作员分钟。150+任务为作者总宣称，公开 `data/tasks.json` 展示77项，不代表全部训练任务；明确区分。
- 950次评估 κ=0.72 vs 双人0.75；35任务447回合压力测试静止/空转/乱推0通过、真实成功105/105、清晰失败≤1/320且不能复现；外部 EmbodiedSWE-Bench 10任务403个官方判负无假阳性，32个假失败源于更严格条件。不是形式化安全保证。
- 29任务每类5条示范、3 seeds，agent 12.7% vs teleop14.1%，base0.1%，差异95% CI −8.5到+6.0百分点；四项 pilot 用每任务50示范、同PPO和阶段奖励、每曲线单次运行、评估128回合（个别曲线点126）。公开 [图表 JSON](https://dextutor.github.io/data/rl_curves.json) 重算首次≥90%的step：lid12 vs15；marble3 vs15；marker21 vs36；lego69 vs108。平均相对减少 (20%+80%+41.667%+36.111%)/4=44.444%。不是墙钟训练加速，也不是所有任务/seed结论。作者报告学生四任务62%→97%，四个单任务最终曲线显示96.83/100/93.75/96.09%。多任务100/100/91/86 对单任务97/100/94/96 平均少2.5百分点；wide布局 lid9→29.5%、lego16.5→37.5%，默认57.5→100%、62.5→97%；lego 判据衍生奖励与阶段奖励在同step均86.7%。
- 真机是双7-DoF Tianji Marvin 臂+各20-DoF Wuji五指手，按模拟布局约1cm匹配，展示4项（marker盖/搬放、LEGO倾倒、marble取放）各2片段为零样本sim2real；没有随机抽样重复回合、真机成功率或时延表，不能将97%套至真机。
- [viewer JS](https://dextutor.github.io/viewer/viewer.js) 调用配置→manifest/program/scene/GLB→nearestCell→fetchRollout→gzip WVR1解码→播放并展示判据；[marker manifest](https://dextutor.github.io/viewer/data/tasks/marker_to_blue_holder/manifest.json) 249条记录，前端排除 missing/unsettled/dropped 后233可选布局。互动拖动映射最近预录成功位置，不是在线求解或实时运行物理仿真；研究系统源码仍未公开。简化 [program JSON](https://dextutor.github.io/viewer/data/tasks/marker_to_blue_holder/program.json) 不能用于直接控制机器人。

## 对 wiki 的映射

- [DexTutor](../../wiki/entities/dextutor.md)
