# 按入链优先核对 100 个详情节点

**排名基线：** [`6115899c`](https://github.com/ImChong/Robotics_Notebooks/commit/6115899ca21496618336a5d48bb43b5181a57438)。此时上一轮全量审计 PR #4747 已合并；健康度已满的页不参与本轮排名。

**口径：** 直接使用仓库 `generate_link_graph.py` 的详情节点与有向边。入链是来自其他详情节点的不同链接来源数；同一来源页的正文与 related 重复引用只算一次，自链和非图谱页不计。按入链降序，平分时按节点路径升序。在固定快照筛除已为 3/3 的节点后再排名，本轮改动不会改变选样顺序。

基线共 **9,229** 个详情节点、**82,258** 条边、**1,631** 个未满分；本轮按序核对到第 **131** 名，**100** 个实际升到 3/3，**31** 个具体证据不足后顺延。排名以固定快照为准，不把同期独立合并或单纯改分数规则计作升级。

完整排名、处理结果和原文归档见 [逐节点 TSV](top-inbound-health-2026-12-12.tsv)。

## 已升到满分的节点

| 排名 | 入链 | 节点 | 健康度 |
| ---: | ---: | --- | --- |
| 1 | 34 | [embodied-station-34-papers-spatial-grounding-technology-map](../../wiki/overview/embodied-station-34-papers-spatial-grounding-technology-map.md) | 1/3 → 3/3 |
| 2 | 27 | [embodied-station-2026-10-18-26-papers-technology-map](../../wiki/overview/embodied-station-2026-10-18-26-papers-technology-map.md) | 1/3 → 3/3 |
| 3 | 26 | [paper-temporal-grpo](../../wiki/entities/paper-temporal-grpo.md) | 1/3 → 3/3 |
| 6 | 23 | [vla-weekly-trends-2026-08-10-part1-technology-map](../../wiki/overview/vla-weekly-trends-2026-08-10-part1-technology-map.md) | 1/3 → 3/3 |
| 7 | 21 | [paper-m4world](../../wiki/entities/paper-m4world.md) | 2/3 → 3/3 |
| 8 | 18 | [paper-da-nav](../../wiki/entities/paper-da-nav.md) | 2/3 → 3/3 |
| 12 | 15 | [dexterous-wm-humanoid-14-papers-technology-map](../../wiki/overview/dexterous-wm-humanoid-14-papers-technology-map.md) | 1/3 → 3/3 |
| 14 | 15 | [humanoid-motion-control-know-how-technology-map](../../wiki/overview/humanoid-motion-control-know-how-technology-map.md) | 1/3 → 3/3 |
| 15 | 15 | [vggt-geometric-state-survey](../../wiki/overview/vggt-geometric-state-survey.md) | 1/3 → 3/3 |
| 16 | 14 | [paper-uni-lavira](../../wiki/entities/paper-uni-lavira.md) | 2/3 → 3/3 |
| 17 | 14 | [paper-wem-world-ego-modeling](../../wiki/entities/paper-wem-world-ego-modeling.md) | 1/3 → 3/3 |
| 19 | 14 | [vla-robustness-9-papers-technology-map](../../wiki/overview/vla-robustness-9-papers-technology-map.md) | 1/3 → 3/3 |
| 21 | 13 | [robot-learning-five-paradigms-taxonomy](../../wiki/comparisons/robot-learning-five-paradigms-taxonomy.md) | 1/3 → 3/3 |
| 22 | 13 | [paper-chronos](../../wiki/entities/paper-chronos.md) | 2/3 → 3/3 |
| 23 | 13 | [paper-hand-visibility-detector](../../wiki/entities/paper-hand-visibility-detector.md) | 1/3 → 3/3 |
| 26 | 13 | [hub-wbc](../../wiki/overview/hub-wbc.md) | 1/3 → 3/3 |
| 27 | 13 | [humanoid-hardware-101-actuation-sensing-chain](../../wiki/overview/humanoid-hardware-101-actuation-sensing-chain.md) | 1/3 → 3/3 |
| 29 | 13 | [vla-with-low-level-controller](../../wiki/queries/vla-with-low-level-controller.md) | 2/3 → 3/3 |
| 30 | 12 | [paper-uniad](../../wiki/entities/paper-uniad.md) | 2/3 → 3/3 |
| 31 | 12 | [clap-cross-embodiment-vla-wm-9-papers-technology-map](../../wiki/overview/clap-cross-embodiment-vla-wm-9-papers-technology-map.md) | 1/3 → 3/3 |
| 33 | 12 | [humanoid-rl-policy-training-five-modules](../../wiki/overview/humanoid-rl-policy-training-five-modules.md) | 2/3 → 3/3 |
| 36 | 11 | [anygrasp-vs-graspnet](../../wiki/comparisons/anygrasp-vs-graspnet.md) | 1/3 → 3/3 |
| 37 | 11 | [zest-vs-sonic-vs-vision-soccer](../../wiki/comparisons/zest-vs-sonic-vs-vision-soccer.md) | 2/3 → 3/3 |
| 38 | 11 | [asimov-v1](../../wiki/entities/asimov-v1.md) | 1/3 → 3/3 |
| 39 | 11 | [flobaroid](../../wiki/entities/flobaroid.md) | 2/3 → 3/3 |
| 40 | 11 | [paper-rapid-vlm-rl](../../wiki/entities/paper-rapid-vlm-rl.md) | 1/3 → 3/3 |
| 41 | 11 | [paper-ros2smolvla](../../wiki/entities/paper-ros2smolvla.md) | 2/3 → 3/3 |
| 42 | 11 | [paper-x-world](../../wiki/entities/paper-x-world.md) | 2/3 → 3/3 |
| 43 | 11 | [open-source-system-reliability-8-papers-technology-map](../../wiki/overview/open-source-system-reliability-8-papers-technology-map.md) | 1/3 → 3/3 |
| 46 | 10 | [fb-bfm-zero-intact-mimic-vla-task-space](../../wiki/comparisons/fb-bfm-zero-intact-mimic-vla-task-space.md) | 1/3 → 3/3 |
| 48 | 10 | [sonic-vs-beyondmimic-vs-sdamp-vs-heracles](../../wiki/comparisons/sonic-vs-beyondmimic-vs-sdamp-vs-heracles.md) | 1/3 → 3/3 |
| 49 | 10 | [open-duck-mini-runtime](../../wiki/entities/open-duck-mini-runtime.md) | 1/3 → 3/3 |
| 50 | 10 | [paper-gala](../../wiki/entities/paper-gala.md) | 1/3 → 3/3 |
| 51 | 10 | [paper-inspect-view-selection](../../wiki/entities/paper-inspect-view-selection.md) | 1/3 → 3/3 |
| 52 | 10 | [paper-lucida-r2s](../../wiki/entities/paper-lucida-r2s.md) | 2/3 → 3/3 |
| 53 | 10 | [paper-real-time-expo-ft](../../wiki/entities/paper-real-time-expo-ft.md) | 2/3 → 3/3 |
| 54 | 10 | [paper-travexplorer](../../wiki/entities/paper-travexplorer.md) | 2/3 → 3/3 |
| 55 | 10 | [contact-rich-manipulation-7-papers-technology-map](../../wiki/overview/contact-rich-manipulation-7-papers-technology-map.md) | 1/3 → 3/3 |
| 58 | 10 | [hub-physics-fidelity](../../wiki/overview/hub-physics-fidelity.md) | 1/3 → 3/3 |
| 59 | 10 | [open-source-system-loop-7-papers-technology-map](../../wiki/overview/open-source-system-loop-7-papers-technology-map.md) | 1/3 → 3/3 |
| 60 | 9 | [hil-vs-mtrg-vs-zest-parkour-imitation](../../wiki/comparisons/hil-vs-mtrg-vs-zest-parkour-imitation.md) | 1/3 → 3/3 |
| 61 | 9 | [mujoco-vs-isaac-sim](../../wiki/comparisons/mujoco-vs-isaac-sim.md) | 1/3 → 3/3 |
| 63 | 9 | [ddt-lab](../../wiki/entities/ddt-lab.md) | 2/3 → 3/3 |
| 64 | 9 | [legbot-mpc-wbc](../../wiki/entities/legbot-mpc-wbc.md) | 2/3 → 3/3 |
| 65 | 9 | [paper-clift-closed-loop-iterative-finetuning](../../wiki/entities/paper-clift-closed-loop-iterative-finetuning.md) | 2/3 → 3/3 |
| 66 | 9 | [paper-crosstracer](../../wiki/entities/paper-crosstracer.md) | 2/3 → 3/3 |
| 67 | 9 | [paper-gift-intermediate-feature-training](../../wiki/entities/paper-gift-intermediate-feature-training.md) | 1/3 → 3/3 |
| 68 | 9 | [paper-hint-robot-manipulation](../../wiki/entities/paper-hint-robot-manipulation.md) | 1/3 → 3/3 |
| 69 | 9 | [paper-minerva-libero](../../wiki/entities/paper-minerva-libero.md) | 1/3 → 3/3 |
| 70 | 9 | [paper-unified-robot-learning-survey](../../wiki/entities/paper-unified-robot-learning-survey.md) | 2/3 → 3/3 |
| 71 | 9 | [paper-video2door-traversal](../../wiki/entities/paper-video2door-traversal.md) | 2/3 → 3/3 |
| 73 | 9 | [sergey-levine-diffusion-expressive-policies](../../wiki/overview/sergey-levine-diffusion-expressive-policies.md) | 1/3 → 3/3 |
| 76 | 8 | [embspatial](../../wiki/entities/embspatial.md) | 1/3 → 3/3 |
| 77 | 8 | [paper-hil-harc](../../wiki/entities/paper-hil-harc.md) | 2/3 → 3/3 |
| 78 | 8 | [paper-irasim](../../wiki/entities/paper-irasim.md) | 2/3 → 3/3 |
| 79 | 8 | [paper-locowm](../../wiki/entities/paper-locowm.md) | 2/3 → 3/3 |
| 80 | 8 | [paper-microsaccade-inspired-event-camera](../../wiki/entities/paper-microsaccade-inspired-event-camera.md) | 2/3 → 3/3 |
| 81 | 8 | [paper-r3-relative-regression](../../wiki/entities/paper-r3-relative-regression.md) | 2/3 → 3/3 |
| 82 | 8 | [paper-survey-sim2real-rl-foundation-models](../../wiki/entities/paper-survey-sim2real-rl-foundation-models.md) | 2/3 → 3/3 |
| 83 | 8 | [paper-wnm-3d-vln](../../wiki/entities/paper-wnm-3d-vln.md) | 1/3 → 3/3 |
| 84 | 8 | [paper-zonda](../../wiki/entities/paper-zonda.md) | 2/3 → 3/3 |
| 85 | 8 | [ego-category-03-world-models](../../wiki/overview/ego-category-03-world-models.md) | 1/3 → 3/3 |
| 87 | 8 | [hub-learning](../../wiki/overview/hub-learning.md) | 1/3 → 3/3 |
| 88 | 8 | [open-source-7-papers-system-structure-technology-map](../../wiki/overview/open-source-7-papers-system-structure-technology-map.md) | 1/3 → 3/3 |
| 89 | 8 | [robot-control-paradigm-rl-intelligent-control](../../wiki/overview/robot-control-paradigm-rl-intelligent-control.md) | 2/3 → 3/3 |
| 90 | 8 | [robot-rl-motion-control-pipeline](../../wiki/overview/robot-rl-motion-control-pipeline.md) | 1/3 → 3/3 |
| 91 | 7 | [cangjie-skill](../../wiki/entities/cangjie-skill.md) | 1/3 → 3/3 |
| 93 | 7 | [open-dreamer](../../wiki/entities/open-dreamer.md) | 2/3 → 3/3 |
| 94 | 7 | [open-duck-mini-viewer](../../wiki/entities/open-duck-mini-viewer.md) | 1/3 → 3/3 |
| 95 | 7 | [paper-3d-ic-joint-navigation-manipulation-planning](../../wiki/entities/paper-3d-ic-joint-navigation-manipulation-planning.md) | 2/3 → 3/3 |
| 96 | 7 | [paper-anycam-vla](../../wiki/entities/paper-anycam-vla.md) | 1/3 → 3/3 |
| 97 | 7 | [paper-anytouch](../../wiki/entities/paper-anytouch.md) | 1/3 → 3/3 |
| 98 | 7 | [paper-demomimic](../../wiki/entities/paper-demomimic.md) | 2/3 → 3/3 |
| 99 | 7 | [paper-depth-wise-probing-driving-vla](../../wiki/entities/paper-depth-wise-probing-driving-vla.md) | 1/3 → 3/3 |
| 100 | 7 | [paper-echo-in-the-steps](../../wiki/entities/paper-echo-in-the-steps.md) | 2/3 → 3/3 |
| 101 | 7 | [paper-embodiedskills](../../wiki/entities/paper-embodiedskills.md) | 2/3 → 3/3 |
| 102 | 7 | [paper-foretime-vla](../../wiki/entities/paper-foretime-vla.md) | 1/3 → 3/3 |
| 104 | 7 | [paper-importance-sampling-pca-av-failures](../../wiki/entities/paper-importance-sampling-pca-av-failures.md) | 2/3 → 3/3 |
| 105 | 7 | [paper-jepa-policy](../../wiki/entities/paper-jepa-policy.md) | 1/3 → 3/3 |
| 106 | 7 | [paper-khatib-sentis-ijhr-2004-whole-body-dynamic-behavior](../../wiki/entities/paper-khatib-sentis-ijhr-2004-whole-body-dynamic-behavior.md) | 1/3 → 3/3 |
| 107 | 7 | [paper-kinebench](../../wiki/entities/paper-kinebench.md) | 2/3 → 3/3 |
| 108 | 7 | [paper-legged-robots-advances-challenges](../../wiki/entities/paper-legged-robots-advances-challenges.md) | 2/3 → 3/3 |
| 109 | 7 | [paper-offroad-global-nav](../../wiki/entities/paper-offroad-global-nav.md) | 2/3 → 3/3 |
| 110 | 7 | [paper-parcelstow](../../wiki/entities/paper-parcelstow.md) | 2/3 → 3/3 |
| 111 | 7 | [paper-physcore](../../wiki/entities/paper-physcore.md) | 2/3 → 3/3 |
| 112 | 7 | [paper-skillcorpus](../../wiki/entities/paper-skillcorpus.md) | 2/3 → 3/3 |
| 113 | 7 | [paper-uni-vlat](../../wiki/entities/paper-uni-vlat.md) | 2/3 → 3/3 |
| 116 | 7 | [humanoid-rl-motion-control-methods](../../wiki/overview/humanoid-rl-motion-control-methods.md) | 1/3 → 3/3 |
| 120 | 6 | [kimodo-cpp](../../wiki/entities/kimodo-cpp.md) | 2/3 → 3/3 |
| 121 | 6 | [paper-atomicvla](../../wiki/entities/paper-atomicvla.md) | 1/3 → 3/3 |
| 122 | 6 | [paper-autohorizon](../../wiki/entities/paper-autohorizon.md) | 1/3 → 3/3 |
| 123 | 6 | [paper-choreo](../../wiki/entities/paper-choreo.md) | 1/3 → 3/3 |
| 124 | 6 | [paper-datafarm](../../wiki/entities/paper-datafarm.md) | 1/3 → 3/3 |
| 125 | 6 | [paper-dream-rsi](../../wiki/entities/paper-dream-rsi.md) | 2/3 → 3/3 |
| 126 | 6 | [paper-dypes-vla](../../wiki/entities/paper-dypes-vla.md) | 2/3 → 3/3 |
| 127 | 6 | [paper-effective-degree](../../wiki/entities/paper-effective-degree.md) | 2/3 → 3/3 |
| 128 | 6 | [paper-generate-track-improve](../../wiki/entities/paper-generate-track-improve.md) | 1/3 → 3/3 |
| 129 | 6 | [paper-motion-cerebellum-t-gmp](../../wiki/entities/paper-motion-cerebellum-t-gmp.md) | 1/3 → 3/3 |
| 130 | 6 | [paper-qwen-drive-1-0](../../wiki/entities/paper-qwen-drive-1-0.md) | 2/3 → 3/3 |
| 131 | 6 | [paper-robointer-1-5](../../wiki/entities/paper-robointer-1-5.md) | 2/3 → 3/3 |

## 本轮暂未补满的高排名节点

这里说明当前实际有缺口的证据，不将暂时不可访问写成永久不存在。
- 第 4 名（24 条入链）[senlanke-weekly-2026-10-26-30-humanoid-quadruped-technology-map](../../wiki/overview/senlanke-weekly-2026-10-26-30-humanoid-quadruped-technology-map.md)：访问原刊返回 Site Unavailable；站内只有 33 项索引，未获完整原刊。 一手入口：https://mp.weixin.qq.com/s/eNLudfSs4fI_9YEiBojtJQ
- 第 5 名（23 条入链）[senlanke-weekly-2026-10-19-23-humanoid-quadruped-technology-map](../../wiki/overview/senlanke-weekly-2026-10-19-23-humanoid-quadruped-technology-map.md)：访问原刊返回 Site Unavailable；站内只有 39 项索引，未获完整原刊。 一手入口：https://mp.weixin.qq.com/s/DBARqsgZl-RdP1LYvAS2rA
- 第 9 名（16 条入链）[humanoid-motion-intelligence-day5-world-models-decision](../../wiki/overview/humanoid-motion-intelligence-day5-world-models-decision.md)：仓库的 Day 5 来源归档称依据用户提供的 27 页 PDF，但当前只有 30 项索引，未发现 PDF 正文；作者项目 README 不能替代本篇全文。 一手入口：https://mp.weixin.qq.com/s/_a3NsB4PTQW1gYVdyg857A
- 第 10 名（16 条入链）[open-source-reproducibility-9-papers-technology-map](../../wiki/overview/open-source-reproducibility-9-papers-technology-map.md)：虽有 2.2 KB 原始档案，内容只有开头、速览和 9 条链接，末尾指向提炼摘要，不能确认覆盖原文逐条正文。 一手入口：https://mp.weixin.qq.com/s/IDeWoG3ykIlyPJJcYpPLhg
- 第 11 名（16 条入链）[robot-open-source-wechat-issue01-curator](../../wiki/overview/robot-open-source-wechat-issue01-curator.md)：原刊返回 Site Unavailable，仓库现有策展摘要与机器人项目的一手链接不能替代第 01 期全文。 一手入口：https://mp.weixin.qq.com/s/3mF9a5Iuk7-WMg4-jCfBtA
- 第 13 名（15 条入链）[embodied-ai-guide-wechat-album-curator](../../wiki/overview/embodied-ai-guide-wechat-album-curator.md)：专辑原始档案是五篇的链接与归纳摘要，部分旧标记有通读，但目前无法证明五篇原稿全链覆盖；项目仓库是同行资源，并非五篇发布原文。 一手入口：https://github.com/TianxingChen/Embodied-AI-Guide
- 第 18 名（14 条入链）[collab-wm-12-papers-technology-map](../../wiki/overview/collab-wm-12-papers-technology-map.md)：原刊返回 Site Unavailable；本地 raw 仅有 13 行占位且正文带省略号。 一手入口：https://mp.weixin.qq.com/s/ZYnIkrJ-9H5KQw2z-AT0qQ
- 第 20 名（14 条入链）[vla-weekly-trends-2026-08-10-part3-technology-map](../../wiki/overview/vla-weekly-trends-2026-08-10-part3-technology-map.md)：第三篇原刊返回 Site Unavailable；本地 raw 仅 10 行并指向整理后索引。第一篇的完整原文不能替代第三篇。 一手入口：https://mp.weixin.qq.com/s/YangjxIBI8830OtlBBn61g
- 第 24 名（13 条入链）[embodied-13-papers-technology-map](../../wiki/overview/embodied-13-papers-technology-map.md)：原刊返回 Site Unavailable；本地 raw 只有标题并指向结构化摘要。ForgetMimic 或 DAVIS 的论文不等于完整 13 篇策展原稿。 一手入口：https://mp.weixin.qq.com/s/4QpQgKEw7BnLFzhG-05uzg
- 第 25 名（13 条入链）[embodied-research-12-papers-technology-map](../../wiki/overview/embodied-research-12-papers-technology-map.md)：原刊返回 Site Unavailable；本地 raw 只有 6 行占位与摘要指针。 一手入口：https://mp.weixin.qq.com/s/QltZwX6nm9x6rMc5zspjFQ
- 第 28 名（13 条入链）[vlm-manipulation-11-papers-technology-map](../../wiki/overview/vlm-manipulation-11-papers-technology-map.md)：原刊返回 Site Unavailable；仓库只有 11 项结构化摘录，未找到该篇原始正文。 一手入口：https://mp.weixin.qq.com/s/nVdJLZxEXzWSfkKohM7mxg
- 第 32 名（12 条入链）[embodied-research-12-papers-recover-wam-technology-map](../../wiki/overview/embodied-research-12-papers-recover-wam-technology-map.md)：仅作者文章目录与归纳：没有保存原发 12 篇盘点正文，不能当作已通读。
- 第 34 名（12 条入链）[quadruped-vln-embodied-workshop](../../wiki/overview/quadruped-vln-embodied-workshop.md)：原始课程仅有截图整理和课表；没有完整教学讲义/演示，原档标未完成。
- 第 35 名（12 条入链）[vla-weekly-trends-2026-08-10-part2-technology-map](../../wiki/overview/vla-weekly-trends-2026-08-10-part2-technology-map.md)：第二篇原始抓取文件只有 5 行标题、链接及抓取备注；不能以二级摘要代替原文。
- 第 44 名（11 条入链）[vla-tamp-planning-11-papers-technology-map](../../wiki/overview/vla-tamp-planning-11-papers-technology-map.md)：原始抓取文件只有页眉/链接/备注，归档仅 11 项摘要；未得作者原发正文。
- 第 45 名（11 条入链）[vla-weekly-trends-2026-08-10-part4-technology-map](../../wiki/overview/vla-weekly-trends-2026-08-10-part4-technology-map.md)：第四篇原始抓取只有 5 行元信息，不能挪用同系列第一篇/第二篇全文。
- 第 47 名（10 条入链）[second-order-optimizers](../../wiki/comparisons/second-order-optimizers.md)：数值优化归档为 MVP 摘要；关联课程原档是未完成的大纲，未获得相关作者原文的完整组合。
- 第 56 名（10 条入链）[contact-rich-sim-10-papers-technology-map](../../wiki/overview/contact-rich-sim-10-papers-technology-map.md)：原始抓取文件只有 5 行元信息；无法将策展摘录及单篇论文当作该盘点全文。
- 第 57 名（10 条入链）[contact-wm-10-papers-technology-map](../../wiki/overview/contact-wm-10-papers-technology-map.md)：原始抓取文件只有 5 行元信息，没有作者原发正文；无法核对原发文章交叉分类。
- 第 62 名（9 条入链）[joint-torque-sensor-selection](../../wiki/concepts/joint-torque-sensor-selection.md)：作者原文返回 HTTP 403，本地 raw 只有导语和摘录指针，无法证明通读：https://mp.weixin.qq.com/s/_Rs6EmAOlqxzP_rLTppWqQ
- 第 72 名（9 条入链）[embodied-resources-reliability-9-papers-technology-map](../../wiki/overview/embodied-resources-reliability-9-papers-technology-map.md)：作者原文返回 HTTP 403，本地 raw 明标「正文（归纳保留）」而非原文全文：https://mp.weixin.qq.com/s/LOvIa6vyWVntc8_UPzHAkg
- 第 74 名（9 条入链）[humanoid-voice-interaction-pipeline](../../wiki/queries/humanoid-voice-interaction-pipeline.md)：第 8.2 节官方课页正文返回「请先登录」，未获得完整课程视频、讲义及实践材料：https://www.shenlanxueyuan.com/course/802/task/33927/show
- 第 75 名（8 条入链）[dexterous-hand-payload-core-metrics](../../wiki/concepts/dexterous-hand-payload-core-metrics.md)：作者原文返回 HTTP 403，现有归档明确未获可核验全文；保留来源且不标通读：https://mp.weixin.qq.com/s/NpZV3edmsoHA65-PjTdLYA
- 第 86 名（8 条入链）[embodied-frontier-algorithms-technology-map](../../wiki/overview/embodied-frontier-algorithms-technology-map.md)：原始落盘是 5 行占位，博客归档只有 36 项节点映射，不能证明文章通读。
- 第 92 名（7 条入链）[motioncode](../../wiki/entities/motioncode.md)：官网业务页可阅，未获运动数据字段、导出格式或可复核交付材料；延续明确缺口。
- 第 103 名（7 条入链）[paper-gwm-first-principles](../../wiki/entities/paper-gwm-first-principles.md)：官网战略页重定向，搜到原厂候选 PDF 路径但未获正文；Motus2 原文并非该报告，不替代。
- 第 114 名（7 条入链）[unitree-dexterous-hand-services](../../wiki/entities/unitree-dexterous-hand-services.md)：现有完整时序仅核对 dex1_1_service@ced3216；尚未完整核对本页覆盖的 Inspire、BrainCo、Linker 另三套官方运行入口。
- 第 115 名（7 条入链）[gwm-closed-loop-5-papers-technology-map](../../wiki/overview/gwm-closed-loop-5-papers-technology-map.md)：仓内公众号原始快照正文明确为节选（18 行）；不能以五篇链接或各自摘要替代策展原文。
- 第 117 名（7 条入链）[modern-robotics-wechat-principles-series](../../wiki/overview/modern-robotics-wechat-principles-series.md)：现有专辑原始快照是十篇索引，尚未逐篇取得并核对同一版全文；不能用 Modern Robotics 教材替代公众号专辑。
- 第 118 名（6 条入链）[kalman-filter-vs-optimization-based-estimation](../../wiki/comparisons/kalman-filter-vs-optimization-based-estimation.md)：现有绑定的 perception.md 仅标题和读毕标记，无原文；待补滤波与因子图两个分支的一手原文并纠正硬件/频率泛化。
- 第 119 名（6 条入链）[self-improving-agents-embodied-lifelong-learning](../../wiki/comparisons/self-improving-agents-embodied-lifelong-learning.md)：现有比较档只记录摘要和项目页，不涵盖各项代码、策略、记忆等更新机制的一手全文。

只核对公开原文、技术文档及需要的源码；不声称跑过训练、仿真或真机。
