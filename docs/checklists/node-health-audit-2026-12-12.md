# 全量节点健康度核对 · 2026-12-12

基线固定为 [`afe7b414`](https://github.com/ImChong/Robotics_Notebooks/commit/afe7b414de38ea96b1e531c2eb733fd4037101ff)。使用站点的 `collect_paths` 和各目录的 `generate_link_graph` 健康度规则；目录 README 非详情节点。计分规则未调整。

基线共 **9,215** 个详情节点：**7,036** 个 3/3、915 个 2/3、1,264 个 1/3。本次补齐 **547** 个，复算后仍有 **1,632** 个未满分。

| 目录 | 0/3 | 1/3 | 2/3 | 3/3 | 合计 |
| --- | ---: | ---: | ---: | ---: | ---: |
| wiki | 0 | 988 | 644 | 7513 | 9145 |
| roadmap | 0 | 0 | 0 | 36 | 36 |
| references | 0 | 0 | 0 | 17 | 17 |
| tech-map | 0 | 0 | 0 | 17 | 17 |

## 逐节点核对清单

按节点路径排序的 TSV：[1–400](node-health-audit-2026-12-12-01.tsv) · [401–800](node-health-audit-2026-12-12-02.tsv) · [801–1200](node-health-audit-2026-12-12-03.tsv) · [1201–1600](node-health-audit-2026-12-12-04.tsv) · [1601–2000](node-health-audit-2026-12-12-05.tsv) · [2001–2179](node-health-audit-2026-12-12-06.tsv)。每行列出前后实测、具体缺项、已有证据或待确认入口。

- **待核对**：当前证据不足以记满分，不代表原文不可获得，也不代表本轮对所有候选做过独立全文检索。
- **已有缺口记录**：只复核仓内标记和可引用的既存原因，不把它当作本轮重新验证的访问状态。
- **本轮核对仍有证据缺口**：核对了指定一手入口或已完成复核，原因与证据另列。
- **已补至满分**：补齐阅读骨架、原文归档或确有证据的草稿状态后，由仓库脚本复算。原有一手通读记录只用于同一作品，未用综述/索引代替单篇全文。

| 剩余原文缺项（可重叠） | 节点数 |
| --- | ---: |
| 未声明 original | 1,547 |
| 归档明确标记未通读 | 83 |

未声明 original 的节点中，580 个已有至少一份带完成标记的附件；需逐项核对作品身份，不能批量认定为原文。

## 本轮确认仍有证据缺口的例子

- [electric-motor-fundamentals](../../wiki/concepts/electric-motor-fundamentals.md)：原作者入口本轮未能读取；仓内 raw 仅说明有 Q1–Q32，没有问答或方程正文。结构摘录不能替代该作者的全文。 [核对入口](https://mp.weixin.qq.com/s/wHQkEv6UdfJd2gE2dTJuLw)。
- [joint-torque-sensor-selection](../../wiki/concepts/joint-torque-sensor-selection.md)：原作者入口本轮未能读取；raw 只保留题名、署名和引言，未保留四类传感路线及指标全文。厂商手册不能代替作者对比。 [核对入口](https://mp.weixin.qq.com/s/_Rs6EmAOlqxzP_rLTppWqQ)。
- [model-hardware-standard](../../wiki/concepts/model-hardware-standard.md)：发布公告及官方项目页仍标为申请制研究预览，未公开规范正文、schema 或官方参考实现。第三方 Open-MHS 不是该规范。 [核对入口](https://modelhardwarestandard.com/)。
- [open-source-humanoid-reproduction-gate](../../wiki/concepts/open-source-humanoid-reproduction-gate.md)：仓库只保存原作者对照框架的章节摘要，缺工时口径和门禁全文；本轮官方入口未取得正文，也未找到可核实的同作者重刊。 [核对入口](https://mp.weixin.qq.com/s/94TLMeN9fgAIt68jQ6dgMA)。
- [quarter-car-active-suspension-lqr-optimization](../../wiki/concepts/quarter-car-active-suspension-lqr-optimization.md)：作者工程模型原文的历史抓取丢失方程，现有 md 为提炼内容；本轮未取得原方程、约束与 fmincon 输入。通用 LQR 或悬架教程不能替代该算例。 [核对入口](https://mp.weixin.qq.com/s/QXGYYRNvsxs7hfG2zwCK3A)。
- [cn-os-alicia-d-vlm-grasp](../../wiki/entities/cn-os-alicia-d-vlm-grasp.md)：固定快照的抓取脚本还依赖使用者工作区内未随仓分发的 MoveIt 控制接口，根目录无许可证；仅能确认公开演示，不能核对完整可运行链和许可边界。 [核对入口](https://github.com/Synria-Robotics/Alicia-D-VLM-Grasp/tree/5350d37268bd43b5800fab29fbfd9b5c93da249d)。
- [cn-os-mechanical-arm-5-0-python](../../wiki/entities/cn-os-mechanical-arm-5-0-python.md)：固定公开树仅有标题性 README，未见当前节点所称的 Python 入口或接口定义；同厂 C++ SDK 是别的仓库，不能代替。 [核对入口](https://github.com/ti5robot/mechanical_arm_5_0_python/tree/43992b827f85dd59566e192ddfa80af5e94a9d8c)。
- [cn-os-ros2ti5dualarmmanipulation](../../wiki/entities/cn-os-ros2ti5dualarmmanipulation.md)：固定公开树的顶层 README 仅两行，实查到 arm1 的描述与 MoveIt 启动/控制器配置但未取到整套双臂集成、通信与验证入口。 [核对入口](https://github.com/ti5robot/ROS2Ti5DualArmManipulation/tree/76a5c0dedb71d3f15fa4cd07ac1ba41e19cf4591)。
- [life-native-interaction](../../wiki/entities/life-native-interaction.md)：公开项目页与仓库仅有展示和站点资产，未见论文、实现、策略或权重；保留 draft。 [核对入口](https://github.com/QihanZhao/LIFe/blob/main/README.md)。
- [motioncode](../../wiki/entities/motioncode.md)：产品资料覆盖 Move、Mind、Media 与仿真兼容性；既存一手核对未确认运动数据规格、导出契约、数据许可或可运行实现。 [核对入口](https://motioncode.ai/)。
- [ouscar-ou-autostar](../../wiki/entities/ouscar-ou-autostar.md)：固定的官方预览只公开 Python CLI 包装和 Windows 二进制，核心工作流引擎未公开；预览许可不是源码许可。 [核对入口](https://github.com/Ouscar-ou/AutoStar/tree/3744aca876a9cc7127d259ee2237b4bb0c24d9e7)。
- [paper-aff-roboafford-a-dataset-and-benchmark-for-enhancing-object](../../wiki/entities/paper-aff-roboafford-a-dataset-and-benchmark-for-enhancing-object.md)：旧归档的 10.1145/3746027.3755653 指另一篇论文；作者列出的原版是 .3758209。本轮取得正式书目，未取得该版全文；RoboAfford++ 是后续独立报告，不能替代。 [核对入口](https://doi.org/10.1145/3746027.3758209)。
- [paper-pai-2306-13085-evalvstrainmismatchkumaretal](../../wiki/entities/paper-pai-2306-13085-evalvstrainmismatchkumaretal.md)：策展页将题名与作者记作 Kumar 等的 Eval-vs-Train Mismatch；原链接 v1 是 Hong、Agrawal、Tachet des Combes 与 Laroche 的 Harnessing Mixed Offline Reinforcement Learning Datasets via Trajectory Weighting（ICLR 2023）。选本轮能取得的原文不能证明是策展页指的同一工作。 [核对入口](https://arxiv.org/pdf/2306.13085v1)。
- [paper-pai-2308-13247-verifiablereinforcementlearningde](../../wiki/entities/paper-pai-2308-13247-verifiablereinforcementlearningde.md)：策展页称 DeepMind 可验证强化学习；arXiv:2308.13247v3 实际为 Neretin 的寡形群与有限域三次型数学论文。检索到多篇验证强化学习论文，未有证据唯一定位此策展标题和机构。 [核对入口](https://arxiv.org/pdf/2308.13247v3)。
- [paper-pai-2312-08591-robotlearningsurvey](../../wiki/entities/paper-pai-2312-08591-robotlearningsurvey.md)：策展页写 Robot Learning Survey、示范学习；arXiv:2312.08591v3 全文是张沐鑫等 Joint2Human，研究 3D 人体生成。缺作者、原题名及正确 DOI，不能拿另一本同主题综述代替。 [核对入口](https://arxiv.org/pdf/2312.08591v3)。
- [paper-sparsetobody](../../wiki/entities/paper-sparsetobody.md)：Live Studio 与回放不是论文的完整 harness、编译和验证链；控制器及机器人资产未覆盖，保留 draft。 [核对入口](https://chongyang-99.github.io/SparseToBody/)。
- [scenario-labs-skills](../../wiki/entities/scenario-labs-skills.md)：固定目录枚举 192 个 SKILL.md，但仅重点正文有核对记录；关联脚本、参考文件和实际 MCP 行为没有全量验证。 [核对入口](https://github.com/scenario-labs/skills/tree/65cdc363ac004173c644c0758265946c1fcdef22)。
- [ode-solving-methods](../../wiki/formalizations/ode-solving-methods.md)：仓内作者文抓取保留了解析与数值小节，但公式在抽取时脱落（例如 §1.1 的阶数示例无方程）；本轮未取得可核对公式的原始页面。官方数值接口文档不能替代这篇综合原文。 [核对入口](https://mp.weixin.qq.com/s/lwU-BERDRRKifsF7nr8wkg)。
- [contact-net](../../wiki/methods/contact-net.md)：旧页归给 Qin 等（2020）的同名题名未能匹配出版商、DOI 或 arXiv；已核实的 Contact-GraspNet 是另一个已有独立节点的工作，不能借它给旧引用补分。 [核对入口](https://arxiv.org/abs/2103.14127)。
- [two-phase-cfd-volume-of-fluid](../../wiki/methods/two-phase-cfd-volume-of-fluid.md)：作者刊文的可用缓存缺公式且只截到 §6.1；本轮按题名和署名复查未取得同一全文。Hirt–Nichols、Hysing 与 Basilisk 是独立原文，不能作为这篇教程通读凭证。 [核对入口](https://mp.weixin.qq.com/s/6R_vskBh9G6JL4VUk4LO4A)。

全表反映固定基线及本次修改，不对基线后的其他合并或上游资料更新作推断。
