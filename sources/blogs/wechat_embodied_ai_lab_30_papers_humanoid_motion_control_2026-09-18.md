# 把最近这批工作重新捋了一遍：人形机器人从数据到全身控制的路线，越来越清楚了

> 来源归档（blog / 微信公众号）

- **标题：** 把最近这批工作重新捋了一遍：人形机器人从数据到全身控制的路线，越来越清楚了
- **类型：** blog
- **作者：** 具身智能研究室（微信公众号）
- **原始链接：** https://mp.weixin.qq.com/s/mpUYlark4cwawDlXJnADmA
- **发表日期：** 2026-09-18（入库日推断）
- **入库日期：** 2026-09-18
- **抓取方式：** WebFetch
- **核对范围：** 核对原始抓取全文本（`sources/raw/wechat_embodied_ai_lab_30_papers_humanoid_motion_control_2026-09-18.md`）与 `RealXiaoze/humanoid-motion-intelligence` 30 篇目录索引。
- **通读：** 已完成
- **原始抓取落盘：** [`sources/raw/wechat_embodied_ai_lab_30_papers_humanoid_motion_control_2026-09-18.md`](../raw/wechat_embodied_ai_lab_30_papers_humanoid_motion_control_2026-09-18.md)
- **关联 GitHub 知识库：** <https://github.com/RealXiaoze/humanoid-motion-intelligence/tree/main>
- **一句话说明：** 30 篇论文按六条问题线（数据可用 → 动作后果 → 感知接入控制 → 身体接触环境 → 调动整个身体 → 连续任务）策展；**30/30 独立 canonical 详情节点均已在本库**（本 ingest **0 新建实体**、**30 复用**）。

## 30 篇 → 本库 canonical 节点

| # | 论文 | 章节 | 项目 / 论文 | wiki（canonical） |
|---|------|------|-------------|-------------------|
| 01 | UMR | 让数据可用 | [GitHub hanyang9/UMR](https://github.com/hanyang9/UMR) | [paper-umr-unified-motion-retargeting](../../wiki/entities/paper-umr-unified-motion-retargeting.md) |
| 02 | EgoHTR | 让数据可用 | [egohtr.github.io](https://egohtr.github.io/) | [paper-egohtr](../../wiki/entities/paper-egohtr.md) |
| 03 | UCAG-P | 让数据可用 | [public-bots.github.io/UCAG-P](https://public-bots.github.io/UCAG-P) | [paper-ucag-p](../../wiki/entities/paper-ucag-p.md) |
| 04 | AnyWorld | 让数据可用 | [xpeng-robotics.github.io/anyworld](https://xpeng-robotics.github.io/anyworld/) | [paper-anyworld](../../wiki/entities/paper-anyworld.md) |
| 05 | VLAct | 让数据可用 | [starvla.github.io/VLAct](https://starvla.github.io/VLAct/) | [paper-vlact](../../wiki/entities/paper-vlact.md) |
| 06 | WALL-SS | 理解动作后果 | [x2robot.com/pages/ss](https://x2robot.com/pages/ss) | [paper-wall-ss](../../wiki/entities/paper-wall-ss.md) |
| 07 | Pelican-Sim 1.0 | 理解动作后果 | [Pelican-Sim1.0](https://zoushilong1024.github.io/Pelican-Sim1.0/) | [paper-pelican-sim](../../wiki/entities/paper-pelican-sim.md) |
| 08 | Riemann-1.0 | 理解动作后果 | [Riemann-1.0](https://riemann-dynamics.github.io/Riemann-1.0-Website) | [paper-riemann-1](../../wiki/entities/paper-riemann-1.md) |
| 09 | GE-Act 2.0 | 理解动作后果 | [ge-act-v2.github.io](https://ge-act-v2.github.io/) | [paper-ge-act-2](../../wiki/entities/paper-ge-act-2.md) |
| 10 | TemporalFlow-VLA | 理解动作后果 | [arXiv:2608.26821](https://arxiv.org/abs/2608.26821) | [paper-temporalflow-vla](../../wiki/entities/paper-temporalflow-vla.md) |
| 11 | FOCUS | 感知接入控制 | [arXiv:2609.02222](https://arxiv.org/abs/2609.02222) | [paper-focus-foot-observation-confidence](../../wiki/entities/paper-focus-foot-observation-confidence.md) |
| 12 | SOLO | 感知接入控制 | [sunpihai-up.github.io/solo](https://sunpihai-up.github.io/solo/) | [paper-solo](../../wiki/entities/paper-solo.md) |
| 13 | PGMT | 感知接入控制 | [luyili.github.io/pgmt](https://luyili.github.io/pgmt/) | [paper-pgmt](../../wiki/entities/paper-pgmt.md) |
| 14 | WM-LOCO | 感知接入控制 | [arXiv:2609.02542](https://arxiv.org/abs/2609.02542) | [paper-wm-loco](../../wiki/entities/paper-wm-loco.md) |
| 15 | ViBe | 感知接入控制 | [lok-i.github.io/vibe-control](https://lok-i.github.io/vibe-control/) | [paper-vibe](../../wiki/entities/paper-vibe.md) |
| 16 | STAR | 感知接入控制 | [stardex-web.github.io/Star](https://stardex-web.github.io/Star/) | [paper-star-vtla](../../wiki/entities/paper-star-vtla.md) |
| 17 | 稀疏结构穿越 | 身体接触环境 | [sparse-3d-traversal](https://nemantor.github.io/sparse-3d-traversal-website/) | [paper-agile-perceptive-traversal-sparse-3d](../../wiki/entities/paper-agile-perceptive-traversal-sparse-3d.md) |
| 18 | SwingBot | 身体接触环境 | [ttbray.github.io/SwingBot](https://ttbray.github.io/SwingBot/) | [paper-swingbot](../../wiki/entities/paper-swingbot.md) |
| 19 | Stay Seated | 身体接触环境 | [arXiv:2608.28090](https://arxiv.org/abs/2608.28090) | [paper-stay-seated](../../wiki/entities/paper-stay-seated.md) |
| 20 | TANGO | 调动整个身体 | [tango-vla.github.io](https://tango-vla.github.io/) | [paper-tango-vla](../../wiki/entities/paper-tango-vla.md) |
| 21 | WholeBodyWAM | 调动整个身体 | [wholebodywam.github.io](https://wholebodywam.github.io/) | [paper-wholebodywam](../../wiki/entities/paper-wholebodywam.md) |
| 22 | DreamMimic | 调动整个身体 | [dreammimic.github.io](https://dreammimic.github.io/) | [paper-dreammimic](../../wiki/entities/paper-dreammimic.md) |
| 23 | SMPC2RL | 调动整个身体 | [pages.rai-inst.com/smpc2rl](https://pages.rai-inst.com/smpc2rl/) | [paper-smpc2rl-loco-manipulation](../../wiki/entities/paper-smpc2rl-loco-manipulation.md) |
| 24 | Contact-Guided RL | 调动整个身体 | [contact-guided-exp](https://tolomeis.github.io/contact-guided-exp/) | [paper-contact-guided-exploration-locomanipulation](../../wiki/entities/paper-contact-guided-exploration-locomanipulation.md) |
| 25 | WEAVE | 调动整个身体 | [xiaohu-art.github.io/Weave](https://xiaohu-art.github.io/Weave/) | [paper-weave](../../wiki/entities/paper-weave.md) |
| 26 | X-WBC | 走向连续任务 | [logosroboticsgroup.github.io/x-wbc](https://logosroboticsgroup.github.io/x-wbc/) | [paper-x-wbc](../../wiki/entities/paper-x-wbc.md) |
| 27 | PAMoR | 走向连续任务 | [arXiv:2608.28213](https://arxiv.org/abs/2608.28213) | [paper-pamor](../../wiki/entities/paper-pamor.md) |
| 28 | SkillX | 走向连续任务 | [yzc0731.github.io/SkillX](https://yzc0731.github.io/SkillX/) | [paper-skillx-humanoid-soccer](../../wiki/entities/paper-skillx-humanoid-soccer.md) |
| 29 | SmoothRL | 走向连续任务 | [Astribot SmoothRL](https://www.astribot.com/en/AI/SmoothRL/) | [paper-smoothrl](../../wiki/entities/paper-smoothrl.md) |
| 30 | Safe-Stop | 走向连续任务 | [junfeng-long.github.io/safestop](https://junfeng-long.github.io/safestop/) | [paper-safe-stop-humanoid](../../wiki/entities/paper-safe-stop-humanoid.md) |

> **非 canonical 入口说明：** [paper-riemann-1-causal-action-video-wam](../../wiki/entities/paper-riemann-1.md) 仅为六路线策展 stub，**arXiv/方法以 [paper-riemann-1](../../wiki/entities/paper-riemann-1.md) 为准**；[paper-open-torque-controlled-modular-robot-solo](../../wiki/entities/paper-open-torque-controlled-modular-robot-solo.md) 为同名不同工作，**勿与 #12 SOLO 混淆**。

## 核心摘录（MVP）

### 1) 六条阅读线

- **摘录要点：** 数据可用（UMR→VLAct）→ 动作后果（WALL-SS→TemporalFlow-VLA）→ 感知接入控制（FOCUS→STAR）→ 身体接触环境（稀疏穿越→Stay Seated）→ 调动整个身体（TANGO→WEAVE）→ 连续任务（X-WBC→Safe-Stop）。
- **对 wiki 的映射：**
  - [30 篇技术地图](../../wiki/overview/humanoid-motion-control-30-papers-technology-map.md)

### 2) 三点观察（策展结论）

- **共享动作语义：** UMR / UCAG-P / X-WBC / WholeBodyWAM / VLAct 都在建跨本体接口。
- **反馈贯穿执行：** FOCUS、TemporalFlow-VLA、SOLO、STAR、SkillX、SmoothRL 把评估拉长到过程。
- **物体结果与停止：** WholeBodyWAM、WEAVE、Safe-Stop 把任务完成质量与中止条件纳入评估。

### 3) 节点去重结论（2026-09-18 核查）

- **30/30** 已有独立 `wiki/entities/paper-*.md` canonical 页；**0** 重复 arXiv ID；本 ingest **不新建论文实体**。

## 对 wiki 的映射

- 阅读坐标：[人形运动控制 30 篇技术地图](../../wiki/overview/humanoid-motion-control-30-papers-technology-map.md)
- 外部总仓：[Humanoid Motion Intelligence](../../wiki/entities/humanoid-motion-intelligence.md)
- 交叉：[humanoid-rl-motion-control-body-system-stack](../../wiki/overview/humanoid-rl-motion-control-body-system-stack.md)

## 当前提炼状态

- [x] 公众号正文抓取
- [x] 30/30 canonical 节点映射核查
- [x] 技术地图页新建
