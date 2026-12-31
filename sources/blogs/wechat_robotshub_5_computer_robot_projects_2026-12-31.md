# 不用买真机！一台电脑就能玩的5个机器人项目：机器鸭拔河、机械臂下棋全拆解（公众号二手综述归档）

> 来源归档（blog / 微信公众号）；仅摘录关键线索并对重要引用溯源核实，不转载原文全文或图片。

- **中文标题：** 不用买真机！一台电脑就能玩的5个机器人项目：机器鸭拔河、机械臂下棋全拆解
- **英文标题（编者译）：** No Hardware Needed! 5 Robotics Projects You Can Run on One Computer: Duck Tug-of-War, Arm Gomoku Explained
- **公众号 / 作者：** RobotsHub（页面署名 `RBH`，原创栏目「具身科普」）
- **发表日期：** 2026-12-31 10:38（页面显示 `Dec 31, 2026, 10:38 AM`）
- **原文链接：** <https://mp.weixin.qq.com/s/xqw-MW5Vu3Tj59mnvCB8MA>
- **类型：** blog / community digest
- **入库日期：** 2026-12-31
- **核对范围：** 通过 Orca 内置浏览器完整读取公众号正文七个章节、表 1–4 及文末 8 条参考资料与第 7 章 8 条项目/账单外链（13 张正文配图未做像素级核查）。同时对文中缺失的独立论文 [ReTrace（arXiv:2610.15814v3）](../papers/retrace_arxiv_2610_15814.md) 完成全文通读与新建 wiki 实体页，并直连核验 Robotics Nation、Hugging Face Reachy Mini、Robomates、LeRobot Unfolding Robotics、Pollen `microduck-challenges`、`specs-microduck`、`TheMuz/eval_kirby_v4_main` 与 `duck.whatled.com` 等一手页面/API；其余仓库及论文交叉核对仓库已有归档。文中部分未附一手链接的趣闻（Moflin、Beni、DAWN/OriHime、LeCopain、HIM Arena、MERA、cinnamon mini 等）未获一手核实。**本页对应二手公众号综述，因此标记为 `未完成`；不作为 wiki 实体页的 `original:` 一手通读依据。**
- **通读：** 未完成
- **核心判断：** 2026 年低成本开源机器人与桌面仿真已将「先在电脑上看回放、改时间轴、跑仿真，再上百元/千元级硬件」门槛大幅压低；真正决定真机成败与可复现性的往往不是更大的端到端模型，而是**数据分布均匀性（覆盖而非单纯条数）、头部/桌面几何标定锁定、供电与过热保护、评测起点拆分，以及跨阶段失败归因与模型调用边界**。

## 七章节提要

1. **同一款机器人，六支队伍，六种玩法**：复盘芬兰 Robotics Nation 2026 暑期挑战赛借出的 8 台 XLeRobot（6 队完赛），指出各队普遍采用「主从示教臂 + ACT/SmolVLA + 规则编排」；VR 头显遥操作轨迹抖动，全部队伍最终改回示教臂。
2. **养一只桌宠，给自己找个开会的搭档**：提及 Moflin、Reachy Mini 社区应用商店（Joel Cohen 会议助手）、NFC 换帽角色切换、Stack-chan 与启元 Q1。
3. **给机器人排节目、换轮滑鞋，带它上赛场**：涵盖 Microduck Arena 才艺赛/拔河赛/偷袜子、Petoi Bittle、cinnamon mini、小小白轮滑步态镜像排错，以及仁川 RoboCup 十一人制展示赛（B-Human 4:0 HTWK）。
4. **自动跟拍和远程接待，谁在操控机器人？**：提及跟拍机器人 Beni、DAWN 咖啡馆 OriHime 远程接待员，以及遥操作数据对齐的必要性。
5. **手把手教机械臂抓杯子、夹玩偶、叠衣服**：对照 Robomates（Barley 抓杯 0/14 → 6/6 的数据覆盖修复及 `chunk auto`→`chunk 1` 混淆变量）、TheMuz（SO-101 夹卡比玩偶位置热图与仅用纠错数据微调的分布漂移）及 LeRobot 双臂叠 T 恤分级评测（铺好再折 vs 揉乱到收好）。
6. **大模型陪你下棋，也能帮你复盘**：梳理 LLM 参与机器人的五种层级（写程序 / 听指令 / 游戏决策 / 在线闭环操控 / 失败复盘），聚焦 LeCopain、SOLVE（UR12e 五子棋与绘画 1.5 mm 修正）、HIM Arena 与 ReTrace（Franka 跨阶段失败归因），并对比 Galbot 仿真暂停等待成本。
7. **只有一台电脑，能玩到哪一步？**：列出 5 个免真机体验入口（TheMuz 回放、Microduck 才艺赛、`specs-microduck`、SimRobot、RUA 仿真），并给出 SO-101 / XLeRobot / Microduck 三档复刻预算与社区分享/回充坞（MicroDock）进展。

## 引用资料一手溯源与核对表

| 编号 | 公众号提及项目 / 资料 | 仓库查重与溯源状态 | 一手链接与核实口径（含差异） |
|---|---|---|---|
| 1 | **ReTrace**（插头插入 0/10 → 8/10） | **新建论文归档 + 实体页（已通读全文）** | [arXiv:2610.15814v3](https://arxiv.org/html/2610.15814v3) · [归档](../papers/retrace_arxiv_2610_15814.md) · [实体页](../../wiki/entities/paper-retrace-failure-attribution.md)。**核实**：Franka FR3 四项真机任务；Astra-low 倒球 0%→100%、插头 0%→80%（各 10 次）。**差异**：公众号称「第一下抓得太靠前，夹爪堵住了插口」；论文 §4.4 Fig. 6 实为「旋转后腕部相机低于插头插脚造成碰撞风险」，经 0.5 rad→0.9 rad 倾斜修正。无公开项目页与代码仓。 |
| 2 | **SOLVE**（UR12e 五子棋与绘画，低 1.5 mm） | **已收录** | [arXiv:2611.34750v1](https://arxiv.org/html/2611.34750v1) · [已有实体页](../../wiki/entities/paper-solve-sparse-keyposes.md)（2026-12-04 已通读）。本轮不重复建页。 |
| 3 | **Robotics Nation 2026 暑期赛复盘**（8 台 XLeRobot、€1500/套、6 队完赛） | **一手页面已直连核实** | [roboticsnation.org/summer-results](https://www.roboticsnation.org/summer-results)（2026-09-28）。**核实**：第 1–3 名 Zuper €3,000 / Primal Intelligence €2,250 / Robomates €1,250；共烧毁替换 8 颗舵机；USB-C PD 重协商断电后改用 Anker 12V 车充口；过热保护 50°C 告警 / 60°C 停机；全部队伍放弃 Quest 3S VR 遥操作。 |
| 4 | **Robomates 调酒师 Barley**（40→73 集，0/14→6/6） | **一手报告已直连核实（代码仓 404）** | [pitch-v3-zh-2026-09-11.html](https://suyang99-xlerobot-build-reports.static.hf.space/pitch-v3-zh-2026-09-11.html)。**核实**：杯位覆盖失衡 16×（r=0.16–0.26），补录 33 集后 CV 0.84→0.37；6/6（95% CI 54–100%，另有 2 集 void）；未见杯位 3/8 与 1/5；54 集头部两自由度标准差 0.0000；掩膜 3.3 ms/帧、25 帧评测 1/25→15/25；`chunk auto`→`chunk 1` 属混淆变量。**异常**：报告页注明的 `github.com/ginagina19992023/Robotic_challenge` 实测返回 HTTP 404。 |
| 5 | **LeRobot 双臂叠衣 Unfolding Robotics**（131 h / 1200 集 / 18/20） | **一手博客已直连核实（硬件口径差异）** | [lerobot-robot-folding.hf.space](https://lerobot-robot-folding.hf.space/)（2026，LeRobot v0.5.1）。**核实**：8 套并行，全量 5,688 集（14.1M 帧、~131 h），精选 HQ 1,200 集（3.2M 帧、~30 h），5,000+ GPUh；π₀/π₀.₅ + SARM + RABC + 相对动作；Exp 2.5 为 90%（Level 1: 100%，Level 2: 80%，各 5 件 × 2 次）。**补充说明**：公众号仅泛指「双臂叠 T 恤」，实际本体为加长上臂（+5 cm）的双臂 **OpenArm**，主手为基于 SO-101 设计的 **OpenArm Mini**（约 €120/臂）。 |
| 6 | **Reachy Mini 应用商店与会议助手**（150+ 作者、200+ 应用） | **一手博客已直连核实** | [huggingface.co/blog/clem/reachymini-appstore](https://huggingface.co/blog/clem/reachymini-appstore)（2026-05-06）· 已有实体 [reachy-mini.md](../../wiki/entities/reachy-mini.md)。**核实**：约 10,000 台装机量；78 岁 Joel Cohen 用 Claude 搭建 Zoom 会议助手（29 位成员、60+ 问题）。 |
| 7 | **小小白（轮滑桌面人形）** | **已收录** | [GitHub](https://github.com/AI-FanGe/A-MicroRobot-that-can-Rollerskate) · [已有实体页](../../wiki/entities/xiaoxiaobai.md)（50 Hz 树莓派 ONNX）。 |
| 8 | **Open Duck Mini v2** | **已收录** | [GitHub](https://github.com/apirrone/Open_Duck_Mini/tree/v2) · [已有实体页](../../wiki/entities/open-duck-mini.md)。 |
| 9 | **Pollen Microduck / MicroDock** | **已收录** | [pollen-microduck.md](../../wiki/entities/pollen-microduck.md) · [microduck-playground.md](../../wiki/entities/microduck-playground.md)（已含 `Vottivott` / MicroDock）。 |
| 10 | **Microduck Challenges（才艺赛/拔河/偷袜子）** | **一手仓 README 已直连核实** | [pollen-robotics/microduck-challenges](https://github.com/pollen-robotics/microduck-challenges)（最近推送 2026-10-30，API 未检出 SPDX 许可证）。**核实**：6 项赛事（含 `got_a_talent` 最多 8 鸭 20 s、`tug_of_war` 1 m 绳/−0.30 m/s/5×45 s 且 1000 轮训练常在第 250–500 轮见顶）。 |
| 11 | **specs-microduck（AR 手势控制仿真）** | **一手仓 README 已直连核实** | [kgediya/specs-microduck](https://github.com/kgediya/specs-microduck)（MIT 许可，最近推送 2026-08-29）。含 Snap Spectacles 端、`bridge.py`、`simulate_gestures.py` 与 MuJoCo WASM 集成补丁。 |
| 12 | **什么鸭 WhatDuck（Microduck 复刻账单）** | **一手站点已直连核实** | [duck.whatled.com](https://duck.whatled.com/)（2026-11-14 更新 BOM）。**核实**：累计实付 ≈¥7,315（含拓竹 X2D 打印机 ¥3,919），整机总成本 ≈¥3,396（含工具与操控装备 ≈¥264、首版报废 ¥99；纯硬件 ≈¥3,033）；飞特 HL-1910-C001 ×17（主线 HD-1910 ×15）+ Radxa ZERO 3W。 |
| 13 | **TheMuz/eval_kirby_v4_main（回放评测集）** | **HF API 已直连核实** | [HF Dataset](https://huggingface.co/datasets/TheMuz/eval_kirby_v4_main)（Apache-2.0，LeRobot v3.0，`so_follower`，20 episodes / 17,603 frames / 30 fps）。 |
| 14 | **B-Human '26 / SimRobot** | **已收录** | [docs.b-human.de/coderelease2026/simrobot/](https://docs.b-human.de/coderelease2026/simrobot/) · [已有实体页](../../wiki/entities/paper-b-human-26-scalable-team-play.md)。 |
| 15 | **Hebbian-Robotics/rua（RUA 仿真）** | **已收录** | [GitHub docs/simulation.md](https://github.com/Hebbian-Robotics/rua/blob/main/docs/simulation.md) · [已有实体页](../../wiki/entities/hebbian-rua.md)。 |
| 16 | **SO-ARM100 / XLeRobot** | **已收录** | [SO-ARM100](../../wiki/entities/painode-170-soarm100.md) · [XLeRobot](../../wiki/entities/xlerobot.md)。 |
| 17 | **Moflin / Beni / DAWN / LeCopain / HIM Arena / Galbot / MERA / cinnamon mini** | **未核实一手链接** | 公众号未附直接链接；本轮仅作为行业与社区背景线索保留，不作为已核实实验数据引用。 |

## 对 wiki 的映射

- [ReTrace 一手论文实体页](../../wiki/entities/paper-retrace-failure-attribution.md)
- [SOLVE 已有论文实体页](../../wiki/entities/paper-solve-sparse-keyposes.md)
- [XLeRobot](../../wiki/entities/xlerobot.md) · [Pollen Microduck](../../wiki/entities/pollen-microduck.md) · [小小白](../../wiki/entities/xiaoxiaobai.md) · [Open Duck Mini](../../wiki/entities/open-duck-mini.md) · [Reachy Mini](../../wiki/entities/reachy-mini.md)
