# 具身智能年末大盘点！39 个新项目，5 大方向

> 来源归档（blog / 微信公众号）

- **标题：** 具身智能年末大盘点！最近具身智能圈又出了哪些新项目？我整理了39个，分为5大方向！
- **类型：** blog
- **公众号 / 作者：** 具身智能研究室（Yuanxq）
- **原始链接：** https://mp.weixin.qq.com/s/M6fdHCm7tk3KcwzC-vupMQ
- **发表日期：** 2026-12-28 09:00（页面 `#publish_time` 显示 `Dec 28, 2026, 9:00 AM`）
- **入库日期：** 2026-12-28
- **抓取方式：** Orca 内置浏览器完整读取正文与链接（无验证页拦截）
- **核对范围：** 核对原始抓取全文本（`sources/raw/wechat_embodied_ai_lab_39_projects_year_end_2026-12-28.md`）并逐项对照 39 个项目在本库的查重结果；对 14 个此前未收录的项目全部追溯 arXiv 全文、项目页与 GitHub 仓库并完成通读核实，区分一手原文事实与公众号转述。
- **通读：** 已完成
- **原始抓取落盘：** [`sources/raw/wechat_embodied_ai_lab_39_projects_year_end_2026-12-28.md`](../raw/wechat_embodied_ai_lab_39_projects_year_end_2026-12-28.md)
- **一句话说明：** 按 5 大方向整理 39 个具身智能新项目；全库查重后确认 **25 项已有 canonical 节点（复用）**、**14 项为本次新建并通读原文**（合计 39/39 全覆盖）。

## 查重与开源状态总表（39 项）

| # | 方向 | 项目 | 公众号所附链接 | 核实 arXiv | 本库状态 | canonical wiki 节点 |
|---|---|---|---|---|---|---|
| 01 | 01 动作数据与跨本体迁移 | MetHoR | [项目页](https://yeezie6.github.io/methor/) · [Repo](https://github.com/Yeezie6/MetHoR) | [2612.28413](https://arxiv.org/abs/2612.28413) | **新建（待开源）** | [paper-methor](../../wiki/entities/paper-methor.md) |
| 02 | 01 动作数据与跨本体迁移 | Comet | [项目页](https://research.nvidia.com/labs/dair/comet/) | [2612.25656](https://arxiv.org/abs/2612.25656) | **新建（coming soon）** | [paper-comet-egocentric-motion](../../wiki/entities/paper-comet-egocentric-motion.md) |
| 03 | 01 动作数据与跨本体迁移 | DexAnchor | [项目页](https://leggedrobotics.github.io/dexanchor/) | [2612.18819](https://arxiv.org/abs/2612.18819) | 已有复用 | [paper-dexanchor](../../wiki/entities/paper-dexanchor.md) |
| 04 | 01 动作数据与跨本体迁移 | MooM | [项目页](https://bear-ty.github.io/MooM_web/) · [Repo](https://github.com/bear-ty/MooM) | [2612.26521](https://arxiv.org/abs/2612.26521) | 已有复用 | [paper-moom](../../wiki/entities/paper-moom.md) |
| 05 | 01 动作数据与跨本体迁移 | EgoTrack | [Repo](https://github.com/blinleaf/EgoTrack) | [2612.25410](https://arxiv.org/abs/2612.25410) | **新建（coming soon）** | [paper-egotrack](../../wiki/entities/paper-egotrack.md) |
| 06 | 02 运动控制与全身行为 | SteerWBC | [项目页](https://steerwbc.github.io/) · [Repo](https://github.com/zhangjingze21/SteerWBC) | [2612.40660](https://arxiv.org/abs/2612.40660) | 已有复用 | [paper-steerwbc](../../wiki/entities/paper-steerwbc.md) |
| 07 | 02 运动控制与全身行为 | SeeBFM | [项目页](https://capfab.github.io/seebfm-media/) | — | 已有复用 | [paper-seebfm](../../wiki/entities/paper-seebfm.md) |
| 08 | 02 运动控制与全身行为 | Hybrid Analytic Differentiability | [项目页](https://diffmjwarp.github.io/) | [2612.29429](https://arxiv.org/abs/2612.29429) | 已有复用 | [paper-hybrid-analytic-differentiability](../../wiki/entities/paper-hybrid-analytic-differentiability.md) |
| 09 | 02 运动控制与全身行为 | DashFORL | [arXiv](https://arxiv.org/abs/2612.39249v1) | [2612.39249](https://arxiv.org/abs/2612.39249) | **新建（录用后开源）** | [paper-dashforl](../../wiki/entities/paper-dashforl.md) |
| 10 | 03 物体交互与全身操作 | HOI2ROI | [项目页](https://hoi2roi.github.io/) | [2612.26246](https://arxiv.org/abs/2612.26246) | 已有复用 | [paper-hoi2roi](../../wiki/entities/paper-hoi2roi.md) |
| 11 | 03 物体交互与全身操作 | 上海交大 Σ-0 | [项目页](https://shengyin1224.github.io/sigma0-humanoid/) | [2612.18396](https://arxiv.org/abs/2612.18396) | 已有复用 | [paper-sigma-0](../../wiki/entities/paper-sigma-0.md) |
| 12 | 03 物体交互与全身操作 | 哈工大深圳 Σ₀ | [arXiv](https://arxiv.org/abs/2612.23701v1) | [2612.23701](https://arxiv.org/abs/2612.23701) | 已有复用 | [paper-sigma0-hitsz-loco-manipulation](../../wiki/entities/paper-sigma0-hitsz-loco-manipulation.md) |
| 13 | 03 物体交互与全身操作 | Discovery-of-Action-Abstraction | [项目页](https://xiaolanliu.github.io/Discovery-of-Action-Abstraction/) · [Repo](https://github.com/xiaolanliu/Discovery-of-Action-Abstraction) | [2612.28315](https://arxiv.org/abs/2612.28315) | **新建（仅静态页）** | [paper-discovery-of-action-abstraction](../../wiki/entities/paper-discovery-of-action-abstraction.md) |
| 14 | 03 物体交互与全身操作 | AGenCode | [项目页](https://agencodeweb.github.io/) · [Repo](https://github.com/Panda-Shawn/AGenCode) | [2612.20951](https://arxiv.org/abs/2612.20951) | 已有复用 | [paper-agencode](../../wiki/entities/paper-agencode.md) |
| 15 | 03 物体交互与全身操作 | GrimoDex | [项目页](https://oscarhuangwind.github.io/GrimoDex/) | [2612.28344](https://arxiv.org/abs/2612.28344) | 已有复用 | [paper-grimodex](../../wiki/entities/paper-grimodex.md) |
| 16 | 03 物体交互与全身操作 | FreeStrike | [Repo](https://github.com/ailab-pku/BadmintonLab-Motion) | [2612.26546](https://arxiv.org/abs/2612.26546) | 已有复用 | [paper-freestrike](../../wiki/entities/paper-freestrike.md) |
| 17 | 03 物体交互与全身操作 | MonoCatch | [项目页](https://richadoxy.github.io/monocatch/) | [2612.26945](https://arxiv.org/abs/2612.26945) | 已有复用 | [paper-monocatch](../../wiki/entities/paper-monocatch.md) |
| 18 | 03 物体交互与全身操作 | AWKN-Mark | [项目页](https://engineai-robotics.github.io/Awaken/awkn-mark/) · [Repo](https://github.com/engineai-robotics/Awaken-HI) | [2612.41209](https://arxiv.org/abs/2612.41209) | 已有复用 | [paper-awkn-mark](../../wiki/entities/paper-awkn-mark.md) |
| 19 | 04 世界模型与通用动作策略 | MEO-WM | [arXiv](https://arxiv.org/abs/2612.29441v1) | [2612.29441](https://arxiv.org/abs/2612.29441) | **新建（未列代码）** | [paper-meo-wm](../../wiki/entities/paper-meo-wm.md) |
| 20 | 04 世界模型与通用动作策略 | Post-training World Models for Control | [arXiv](https://arxiv.org/abs/2612.29520v1) | [2612.29520](https://arxiv.org/abs/2612.29520) | **新建（未列代码）** | [paper-post-training-world-models-control](../../wiki/entities/paper-post-training-world-models-control.md) |
| 21 | 04 世界模型与通用动作策略 | RoboForcing | [项目页](https://unia0735.github.io/roboforcing/) · [Repo](https://github.com/UNIA0735/roboforcing-code) | [2612.28590](https://arxiv.org/abs/2612.28590) | 已有复用 | [paper-roboforcing](../../wiki/entities/paper-roboforcing.md) |
| 22 | 04 世界模型与通用动作策略 | Pelican-Sim 2.0 | [项目页](https://zoushilong1024.github.io/Pelican-Sim2.0/) · [Repo](https://github.com/Open-X-Humanoid/Pelican-Sim2.0) | [2612.28983](https://arxiv.org/abs/2612.28983) | 已有复用 | [paper-pelican-sim-2-0](../../wiki/entities/paper-pelican-sim-2-0.md) |
| 23 | 04 世界模型与通用动作策略 | State World Models | [项目页](https://ivg-yanranzhang.github.io/StateWorldModel/) · [Repo](https://github.com/Zhangyr2022/StateWorldModel) | [2610.26811](https://arxiv.org/abs/2610.26811) | **新建（已开源 Apache-2.0）** | [paper-state-world-models](../../wiki/entities/paper-state-world-models.md) |
| 24 | 04 世界模型与通用动作策略 | PAVXploreRL | [Repo](https://github.com/Social-AI-Studio/PAVXploreRL) | [2607.16602](https://arxiv.org/abs/2607.16602) | **新建（已开源）** | [paper-pavxplorerl](../../wiki/entities/paper-pavxplorerl.md) |
| 25 | 04 世界模型与通用动作策略 | ForceWorld | [项目页](https://forceworldsimulator.github.io/) | [2612.30334](https://arxiv.org/abs/2612.30334) | **新建（未列代码）** | [paper-forceworld](../../wiki/entities/paper-forceworld.md) |
| 26 | 04 世界模型与通用动作策略 | Act by Drawing | [arXiv](https://arxiv.org/abs/2612.32223v1) | [2612.32223](https://arxiv.org/abs/2612.32223) | **新建（未列代码）** | [paper-act-by-drawing](../../wiki/entities/paper-act-by-drawing.md) |
| 27 | 04 世界模型与通用动作策略 | WAIM | [项目页](https://sparkgod1.github.io/waim/) | [2612.26898](https://arxiv.org/abs/2612.26898) | 已有复用 | [paper-waim](../../wiki/entities/paper-waim.md) |
| 28 | 04 世界模型与通用动作策略 | Visual Thought Action Model (VTA) | [项目页](https://visual-thought-action-model.github.io/) | [2612.19032](https://arxiv.org/abs/2612.19032) | 已有复用 | [paper-visual-thought-action-model](../../wiki/entities/paper-visual-thought-action-model.md) |
| 29 | 04 世界模型与通用动作策略 | Cosmos-Latent-Policy | [项目页](https://zyshan0929.github.io/Cosmos-Latent-Policy/) | [2612.23913](https://arxiv.org/abs/2612.23913) | 已有复用 | [paper-cosmos-latent-policy](../../wiki/entities/paper-cosmos-latent-policy.md) |
| 30 | 04 世界模型与通用动作策略 | GoWAM | [项目页](https://go-wam.github.io/) · [Repo](https://github.com/Go-WAM/GoWAM) | [2612.28160](https://arxiv.org/abs/2612.28160) | **新建（已开源 MIT）** | [paper-gowam](../../wiki/entities/paper-gowam.md) |
| 31 | 04 世界模型与通用动作策略 | NaviWAM | [arXiv](https://arxiv.org/abs/2612.30565v1) | [2612.30565](https://arxiv.org/abs/2612.30565) | **新建（未列代码）** | [paper-naviwam](../../wiki/entities/paper-naviwam.md) |
| 32 | 05 任务规划与长程自主执行 | XR-Harness | [项目页](https://x2robot.com/pages/xr-harness) · [Repo](https://github.com/X-Square-Robot/xr-harness) | [2612.26417](https://arxiv.org/abs/2612.26417) | **新建（已开源 MIT）** | [paper-xr-harness](../../wiki/entities/paper-xr-harness.md) |
| 33 | 05 任务规划与长程自主执行 | Native-RUA | [项目页](https://wzdthu.github.io/NativeRUA/) · [Repo](https://github.com/WZDTHU/NativeRUA) | [2612.28879](https://arxiv.org/abs/2612.28879) | 已有复用 | [paper-native-rua](../../wiki/entities/paper-native-rua.md) |
| 34 | 05 任务规划与长程自主执行 | StreamRUA | [项目页](https://synsis.github.io/StreamRUA/) · [Repo](https://github.com/synsis/StreamRUA) | [2612.26902](https://arxiv.org/abs/2612.26902) | 已有复用 | [paper-streamrua](../../wiki/entities/paper-streamrua.md) |
| 35 | 05 任务规划与长程自主执行 | PEAR-Go | [项目页](https://czg1225.github.io/PEAR-Go-Project-Page/) · [Repo](https://github.com/czg1225/PEAR-Go) | [2612.29072](https://arxiv.org/abs/2612.29072) | 已有复用 | [paper-pear-go](../../wiki/entities/paper-pear-go.md) |
| 36 | 05 任务规划与长程自主执行 | WBC-Agent | [项目页](https://wbc-agent.github.io/) · [Repo](https://github.com/sihengz02/WBC-Agent) | [2612.32725](https://arxiv.org/abs/2612.32725) | 已有复用 | [paper-wbc-agent](../../wiki/entities/paper-wbc-agent.md) |
| 37 | 05 任务规划与长程自主执行 | Body-of-Thought | [项目页](https://jaraxxus-me.github.io/BoTBench/) | [2612.37604](https://arxiv.org/abs/2612.37604) | 已有复用 | [paper-body-of-thought](../../wiki/entities/paper-body-of-thought.md) |
| 38 | 05 任务规划与长程自主执行 | RUABench | [项目页](https://ruabench.github.io/) · [Repo](https://github.com/RLinf/RUABench) | [2612.25287](https://arxiv.org/abs/2612.25287) | 已有复用 | [paper-ruabench](../../wiki/entities/paper-ruabench.md) |
| 39 | 05 任务规划与长程自主执行 | RoboQuiz 1.0 | [项目页](https://roboquiz.github.io/) · [Repo](https://github.com/roboquiz/roboquiz) | [2612.25717](https://arxiv.org/abs/2612.25717) | 已有复用 | [paper-roboquiz-1](../../wiki/entities/paper-roboquiz-1.md) |

## 对公众号转述与一手原文的核对差异说明

1. **EgoTrack 真机数据**：公众号表格写「整项完成 3/36 vs 14/36」，与 arXiv:2612.25410 Table 1（8.3% vs 38.9%）一致；原文另报告 80 条遥操作基线（44.1% / 7/36）与双臂搬箱任务（12/15 vs 0/15）。
2. **PAVXploreRL 发表时间**：该公众号盘点称「最近新项目」，实际一手 arXiv:2607.16602 首版提交于 **2026-07-18**（v3 修订于 2026-09-10），且 GitHub 仓最后推送为 2026-10-06；**State World Models**（arXiv:2610.26811）首版提交于 **2026-10-19**（v2 修订于 2026-12-13）。
3. **开源状态核实**：公众号文内将 `MetHoR`、`Discovery-of-Action-Abstraction` 标作「项目仓库 / 项目资料」，经核查 GitHub API 实际目录，前者仅含 `README.md` 与 `assets/`，后者明确声明仅静态网站且不含训练/推理代码；`EgoTrack` 仓库亦仅含 README 与图片（Code coming soon）。真正可运行的开源仓库为本次新建 14 项中的 **4 项**：`StateWorldModel`（Apache-2.0）、`PAVXploreRL`（无 LICENSE）、`GoWAM`（MIT）、`xr-harness`（MIT）。
4. **既有节点 URL 对齐提示**：`paper-steerwbc.md` 中既有 `code:` 指向 `SteerWBC/steerwbc.github.io`，公众号所列为 `zhangjingze21/SteerWBC`；本 PR 聚焦 14 个新项目入库与 39 项总览，既有 25 页均为 3/3 健康度，仅在总表登记对应链接供后续核查。

## 对 wiki 的映射

- 总览技术地图：[具身智能年末 39 项目技术地图](../../wiki/overview/embodied-ai-year-end-39-projects-technology-map.md)
- 上游同源知识库：[Humanoid Motion Intelligence](../../wiki/entities/humanoid-motion-intelligence.md)
- 前期同系盘点：[人形运动控制 30 篇技术地图](../../wiki/overview/humanoid-motion-control-30-papers-technology-map.md)
