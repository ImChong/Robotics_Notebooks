# One Trajectory, Many Worlds: Scaling Robot Video-Action Data with Quality-Aware Generative Re-Rendering

- **类型：** paper / dataset
- **团队：** 中国科学技术大学、清华大学、浙江大学、香港城市大学、香港科技大学、哈尔滨工业大学及独立研究者；Yuzhuo Chen、Xinyu Wang、Huafeng Shi、Haoqin Hong 等。
- **原文：** [arXiv:2612.43752v1](https://arxiv.org/abs/2612.43752v1) · [PDF](https://arxiv.org/pdf/2612.43752v1)，2026-12-27。
- **项目：** https://suchenl.github.io/ManyWorlds/
- **代码：** https://github.com/Suchenl/ManyWorlds （Apache-2.0，固定提交 250155a5a80f0779b76f7901ff6b7ba541d8e74a）。
- **数据：** https://huggingface.co/datasets/Suchenl/ManyWorlds-81K （非 gated，license:other，固定 61e0f0ffc0807be515873fb48286f9c6eb6cdcc1，全部文件元数据合计461,670,191,794 B）；[ModelScope](https://modelscope.cn/datasets/suchenl/ManyWorlds-81K) 为作者提供入口。
- **核对范围：** 2026-12-30 通读 v1 PDF 全68页（§1–12，参考文献，附录 A–F、S1–S43），SHA256 eaf3d72d243904edd54cd402bef690e280d2486017398a8a7d38ba4aa7383ce6；README、许可、核心实现、发布配置、HF数据卡及许可清单。150 Python AST通过；作者 paper_results/reproduce.py 校验两CSV并重算统计；7条原始 gate.evaluate CPU断言通过。未训练、未下载视频分片、未运行GPU生成或真实机器人。
- **通读：** 已完成

## 方法、证据和数据
- 源视频与动作分离，原始source-frame index用于动作、状态、时间戳对齐；最多243帧，不重新对齐到生成运动时间。仅状态数据下一状态作动作目标。证据来自SAM3.1/2.1、CoWTracker及可用投影、接触信号。六类修改：场景、灯光、材质、干扰物、机器人外观、物体替换；五种外观180文本，30%按hash分流场景适配，其余固定库，物体尺寸比0.8–1.25的强替换需验证可抓。冻结 H3-turbo 4步，输入 RGB+文本、无动作张量，不生成新动作。
- 冻结 v11 检查 camera SIFT归一角点≤0.10／ECC≤0.03且corr≥0.3，运动对称PCK0.03≥0.6701（coverage≥0.3；否则单边PCK0.05阈值0.628、source ceiling低时0.85倍，<0.3跳过），物体轨迹误差≤0.30，幽灵部件概率<0.2或0.5，初始提前完成p_leak<0.3，机器人RAFT warp差≤20、背景0.0861/材质0.043，亮度≥15或≥8且机器人灰度动态范围≥25；编辑概率普通≥0.5/物体≥0.93。源码默认非最终发布模式，必须显式 rule="v11", require_edit=True（数据发布另要求 require_view=True）；缺失关键分数unscored，无法可靠估计物体/运动时记录skip。小位移、抓取事件/接触、深度或力无法由这些检查证明。
- 80,894 pair、162h，6414记录中一条重复→6413源；14域25本体、129272请求141525尝试，保留62.6%，其中63512四类核心分数齐全，20990 strict（25.9%）；实际视频与动作仍可不对齐。HF size API 87,307行是 pairs 80,894 + sources 6,413 两配置相加，不是新增pair；235 shard、逐源许可。作者代码许可不代表数据授权；AgiBot、Galaxea、RealSource CC BY-NC-SA 4.0，RH20T研究/分区许可需确认，Table30未标；DROID、RoboCasa、RoboMIND、RoboTwin metadata部分写None，需查上游而不能直接商用；RoboCOIN上游 gated；YAM Apache2.0。未发布原始视频、失败候选、完整历史与个体判断。

## 实验与适用边界
- 四RoboTwin任务×50原演示，184源有6候选、1104首试，Verified与Unverified均625额外片（共享400），每源数量相等、优化轮次匹配、三训练种子×50评估种子×4任务×6设置=3600/组。聚合成功数：562 source、1071传统2D、1185加强2D、1052随机、1380筛选、1363混合。筛选+9.1pp vs随机（22/24单元优），+5.4pp vs加强2D（15/24单元优，只有2/4任务更好）；剔除Bell后比加强2D低0.8pp。新背景和Mixed更有收益；相机姿态47.3 vs普通2D 50.1，桌高23与23，新增动作域随机化五种设置优于筛选。只一次随机选样跨三个训练种子、复用历史Verified训练；不是等总成本或普适优越性。
- FR3+Robotiq 2F-85，110真机示范两任务；三种策略π0.5、Diffusion Policy、Fast-WAM各10次/任务/设置，60/格，同样1481外视角合成，腕视角2/410过筛因此始终原图。三偏移随机35.6→筛选45.0，Clean 71.7→76.7；不是跨本体实测。
- 分层人工审计100（60接受/25仅start拒/15其他），动作不兼容估计23.9→3.3%（95% CI 0–8.5）；联合精度67.2→87.7%、recall79.2%；总体不可用21.3→7.2。双审40样本动作κ.92、编辑κ.26；模型审计独立300源288，Opus25→7%、GPT12.4→4.8动作不兼容，仍有15.8/19.8总体不可用率。去掉motion后动作不兼容11.8%，去掉edit则保留无变化样本而总体不可用10.5%。
- 审计432接受片中407可跟踪，估计28%偏差≥2源帧（真机36%/仿真12%），p90 258ms；全数据3726被长窗标记、9117短窗标记、3119同时标记，警报不是错误率。手指时间偏差无可靠门控，26个保留仿真回放468 shift仅186被新开度诊断捕获、780 intact误报18；无实测接触保证。Bottles单种子+3帧局部错位实验closure20/50 vs aligned20/50、approach23/50，不能判定普遍容忍阈值。
- 历史180配对RGB输入128/180 vs机器人FK-only 5/180；200请求原生输入比较H3 63%、Cosmos42.5、VACE33.5、RoboTransfer13，realism分类排序正好逆序，不能归因架构；72同请求H3 4步8.0 vs40步1.1 accepted/GPU-h（含校验），生产4508.6 GPU-h（生成2349.9、检验2158.7）17.9 accepted/GPU-h，不能等成本外推。多视图为单种子小规模额外研究，真实估计mask无确定跨视角提升。
- 作者复算脚本输出上述计数、权重敏感性及人工审计点估计；7 CPU gate fixture：通过、泄漏、运动、edit、ghost拒绝、缺失leak未评分、缺失object被记录而可通过。仅统计/逻辑复核，不代表生成或策略复现。
