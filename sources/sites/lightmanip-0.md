# LightManip-0: The Shape of Physical Intelligence · 亮源新创官方技术报告

- **原文：** [中文报告](https://www.lightorigins.com/blog/lightmanip-0) · [英文报告](https://www.lightorigins.com/en/blog/lightmanip-0)
- **机构：** 亮源新创（Light Origins），深圳亮源新创科技有限公司
- **作者：** Light Origins Team；官网列 Jiaming Zhou、Teli Ma、Qiming Zhang、Liang Pan 为共同一作，其余作者名单见原文末节
- **发布日期与复核日期：** 2026-12-24。官方 HTML TechArticle 元数据 datePublished 与正文一致。
- **核对范围：** 官方中英文报告全部章节、图 1–12 文字/图注、视频 1–2 标签、32 名作者名单及 12 项参考来源；检查实际交互图表 bundle 及训练样本展示 bundle 的内嵌指标和结构化样本；未逐帧观看所有视频、未逐篇通读其他被引用研究。报告为原始技术博客，未核实同名 arXiv 或额外 PDF。
- **通读：** 已完成
- **开放入口：** [API 控制台](https://platform.lightorigins.cn/) · [官方开发文档](https://platform-docs.lightorigins.cn/zh-cn/models/manipulation/)；[API 核查归档](lightmanip-0-api.md)
- **许可：** 官方报告页保留版权；未发现该模型权重、训练源码许可。

## 按章节归纳

1. 摘要/图1–3：同一 causal autoregressive sequence 中融合指令、视觉、显式具身计划及离散动作 token；慢 System 2 分解、锚定任务，快 System 1 连续视觉反馈。以 z 为具身计划，分别给定 (o,g) 与 (o,g,z) 建模意图和动作；以计划缩小多解动作分布，不声称所有任务严格单峰。动作分词器压缩连续轨迹块，执行期解码；新图像与动作块交替，子目标或物理约束变化才更新计划。同一计划可跨数十控制步保持；报告未披露模型参数量、底座型号、内部 token 数/码本尺寸/动作表示训练细节或模型推理频率。
2. 图4：多源预训练来自单臂/桌面双臂/双臂人形遥操作、手持 UMI 及 LightSim 仿真，共享多视角视频、具身计划、二维空间点和连续轨迹的交织结构。官网实际 gallery bundle 含 24 个展示 episode（公开机器人、UMI、仿真各 8），不是训练集全量或训练/评测分割证据。例 public-01 YAM 双臂三相机（448×336）、30 FPS 777 帧 25.9s，9 个计划段，38 个展示 token rows；左手持袋口，右手取瓶，点 p1/p2 为 main camera 的归一化二维坐标。该样本展示轨迹降采样约 5 Hz，为相对首帧 EEF 位移（m）、夹爪开度 [0,1]；展示中的 frame/tokenStream 构成 24 prompt、117 reasoning、246 image、246 action rows，action row 为时间段与位移/夹爪摘要，不是离散 tokenizer ID，也不能保证真正控制块时长/频率。各演示原生 FPS 3–30、展示采样 3/4.67/5 Hz。
3. 图5：留出集离散动作 CE 与单/双臂闭环成功率表现相关；实际图表数据列 33 组单/双臂点，复算 Pearson r 分别约 -0.9622、-0.9350（由展示数据计算，不是额外公布的统计量）。关联性限这些训练配置与内部评估，不说明所有模型/环境同样线性，更不保证因果。
4. 图6：作者拟合三源配比在固定 Token 和预计成本两种约束下的损失曲面；Token 预算 UMI 与 Teleop 为主，资金预算仿真占比大幅增加。按官网图形坐标反算的约略标记比例（UMI / Teleop / Sim）为 45/35/20 → 32/11/57，仅图示近似而非官方精确训练配方。最优点附近损失较平缓；单位成本由估算得来，没有完整边际成本曲线，仿真数据质量和价值随模型能力改进会变。
5. 图7：SFT 学习成功与恢复，再在 LightSim 重建真实任务，同一初态并行 rollout，比较任务结果和动作质量后更新并迁回真机。LightSim CPU、同 GPU 共置 LightRender 批量 ray tracing + policy inference，图像直接写 CUDA tensor；单 worker microbatch 重叠仿真与渲染/推理，多 worker 异步完成足量轨迹才触发更新，未完成轨迹继续旧策略供后续更新，CPU 预取下一场景。作者报告端到端 RL 吞吐约 2.3× 初始基线；未提供硬件总量、绝对吞吐、RL 算法完整推导或 stale-policy 修正细节。
6. 图8：内部仿真评测与 RL 训练同任务族，最优 SFT（各指标各自最佳检查点）总/单臂/双臂 50.9/54.0/45.8% → RL 67.1/71.7/59.4%。67.1% 为报告加权整体，不是两类无权均值，也非真机泛化率。
7. 图9：耗时仅比较两策略均完成的回合，仿真时间中位 15.0→9.5s，87% 更快，不含模型推理；抓空回合减少47%（相对）。发生抓空时同一夹爪重试 53→83%，成功复抓耗时中位10.5→4.1s，仅计后来同一夹爪成功抓取的回合；最终成功率35→70%，无额外重试奖励是作者说明。仿真首次抓空距离阈值为离未抓目标 3cm，曲线用1s高斯带宽平滑，每条曲线横轴外不超过6.3%。真机只给定性动作更顺滑、更快、重试更果断。
8. 图10：三套双臂数字孪生相同 6 任务，Flexiv Rizon 4s / I2RT YAM / X2Robot Desk，单权重 54.0/44.8/32.6、宏均43.8%。Ora 7.3/47.5/5.0、均19.9；Dream-1 7.6/25.9/0、均11.2；Wall-X 0/4.9/16.8、均7.2。YAM 单体上 Ora 高于 LightManip；不能主张所有本体都第一。视频 2 的双臂、四足、人形同指令真机片段为定性演示，不能混淆为图10的数字孪生定量实验。
9. 图11：RoboDojo Open-8，ARX X5，作者报 overall SR28.5%（progress31.9），非通用抓取7任务22.0%（progress25.9），最优基线 Ora10.5%/3.1%。实际图表数组任务顺序为通用抓取/对齐积木/算式求解/堆叠积木/分类/传送带抓取/收纳工具/按指令倾倒，LightManip SR为74/76/26/26/26/0/0/0，progress 74/76/26/35.6/42.2/0/1.5/0。非抓取任务仍三项零成功；不能把进度分当成功率。报告未列逐任务试验分母、硬件真实运行证明或共同基线预算细节。
10. 图12：同一 checkpoint 改输入不改权重；RoboTwin 2.0 七任务每任务100回合（每条件700），简指令57.4→具身计划75.1%（+17.7pp）；逐项订书机92→99、放空杯82→98、盖章68→100、放天平55→78、放面包51→79、开微波炉53→45、三层叠块1→27。计划有助于六项而开微波炉退化，不代表所有场景受益或已经验证在线生成计划与给定计划等价。
11. 结论强调规模化数据、仿真与推理的共同作用；报告没有量化的真机统一回合数、控制闭环时延统计或精确开放训练配方。公开 API 文档的能力边界（单/双臂两指夹爪、30Hz 命令目标、当前不支持灵巧手与边走边操作）与技术报告展示必须分开。

## 官方公共展示资源（不是模型源码）

- [实际报告交互 bundle](https://www.lightorigins.com/_astro/BlogLightManip0Page.astro_astro_type_script_index_0_lang.Bz-D6Naj.js)，SHA256 a2acc28f86812b5f93b39ab3c6552fee1d3fb501dc49dce7b6cb40b267fdf5a9；核对绘图代码内置的 Fig5 33组数据、Fig6 曲线标记位置、Fig10–12 各分项结果。
- [实际 gallery bundle](https://www.lightorigins.com/_astro/gallery.D1YI1iWB.js)，SHA256 69cd0673d27458ab417306f1ee72ee125a59e92b34ed1f997768bb4705360d17；内嵌24条 episode 元数据、计划段、坐标点、相对 EEF 曲线与时段摘要，可供网页回放。HTML 的空状态提示不等于数据缺失：JS 读本地嵌入对象并填 UI；旧 `data/gallery-data.js` 猜测路径返回404，不当成训练集链接。
- [GitHub 组织](https://github.com/lightorigins) 公共清单仅 LightNav-0、Light-INSIGHT-Bench、Light-O1、LightNav-0.5；[Hugging Face 组织](https://huggingface.co/LightOriginsHQ) 当前公开清单仅 LightNav-0、LightNav-0.5、Light-O1-Preview。可推理 API 已有文档和授权机制；未发现 LightManip-0 确认公开权重或训练/服务端代码。直达同名 GitHub 返回404，HF 返回401，不能推断私有仓是否存在。

- [官方 API 入口、协议和本地客户端核查](lightmanip-0-api.md)
- [详情节点](../../wiki/entities/lightmanip-0.md)
