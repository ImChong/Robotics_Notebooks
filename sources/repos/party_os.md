# Party_OS

> 来源归档

- **标题：** Party OS
- **类型：** repo（人形机器人研发基础设施聚合）
- **来源：** Roboparty（GitHub 组织）
- **链接：** https://github.com/Roboparty/Party_OS
- **官网：** https://lab.roboparty.com
- **入库日期：** 2026-07-14
- **路线核查：** 2026-10-06（仓库复核 2026-10-27；2026-11-21 再次核对）
- **核对范围：** 2026-12-08 通读 [官方 Party OS 简介](https://roboparty.com/documents/party-os?doc=introduction&lang=zh)及固定版中英文 README 的路线图、子项目、数据索引、Star 历史与许可，核对路线生成脚本与 RoboHome 发布说明。未把所有下游项目视作本轮已通读或验证。
- **通读：** 已完成
- **一句话说明：** RoboParty Lab 的人形机器人研发底座，连接本体、数据、训练、动作工具链、Sim2Real、真机验证与开源发布，首批开源 MimicLite、UFO、hhtools 三项工具链。
- **沉淀到 wiki：** 是（`wiki/entities/party-os.md`、`wiki/overview/roboparty-lab-party-os-technology-map.md`）

---

## 核心定位

Party OS 是 RoboParty Lab 对外沉淀的 **开放研发基础设施**，目标是把人形机器人研发中最耗时、最分散、最难复现的底层能力做成可复用模块，让开发者把时间花在真正前沿的问题上。

与 [roboto_origin](roboto_origin.md) 的关系：从「开源一台人形机器人」演进到「建设开源人形机器人基础设施」。

---

## 首批开源子模块（2026-07）

| 模块 | 职责 | 仓库 |
|------|------|------|
| MimicLite | 监督学习运动跟踪训练与跨 codebase 部署 infra | https://github.com/Roboparty/MimicLite |
| UFO | 无监督 RL 控制开发框架（训练 + 数据 + 表征 + 真机遥操） | https://github.com/Roboparty/UFO |
| human-humanoid-tools | Human-to-Humanoid / R2R 动作重定向与数据工作台 | https://github.com/Roboparty/human-humanoid-tools |

---

## Lab 四方向路线图（文内规划）

- **Humanoid Locomotion** — 数据 infra、Sim2Real/Real2Sim、BFM 通用运动模型
- **Humanoid Perceptive Interaction** — 基础运动 + HSI/HOI
- **Humanoid Whole-Body Manipulation** — BFM 基座 + VLA/World Model
- **Agentic Humanoid** — Agent + Skills 架构

---

## 对 wiki 的映射

- 公司入口：[RoboParty](../../wiki/entities/roboparty.md)与[公司路线对照](../../wiki/comparisons/robot-foundation-model-company-paths-2026.md)。

## 公司路线补核（2026-10-06）

- README 直接列出[人形机器人运动控制 Know-How](https://roboparty.feishu.cn/wiki/GvUxwKVeNiGa7kku6vEcvqfKn87)。按 Agent Reach 的 Jina Reader 路径重试后已读开篇与学习路线部分正文，并用浏览器核查目录；缺少历史快照，新增章节仍不能确认，见[Know-How 来源归档](../sites/roboparty_motion_control_knowhow.md)；整机研发文档另见 [Roboto Origin 文档归档](../sites/roboparty_com_roboto_origin_doc.md)。
- 已公开模块入口为 hhtools、MimicLite、UFO 和 INTACT-JEPA；数据生成模块仍标「即将开源」。VLA / Agentic Humanoid 是演进方向，不能据聚合 README 推定完整实现已发布。
- [Lab 门户](https://lab.roboparty.com/)实际展示 Locomotion / Perception / Manipulation / Agent 四方向，以及 TeCH、INTACT 成果。
- hhtools 有 CLI / Web / 桌面及 Agent 接口；外部 GVHMR、SMPL 系列模型文件不由工具依赖安装替代。MimicLite 当前入口拆到训练、框架、数据工具和 sim2real 四仓，提供 PPO / ROA 策略及数据下载入口；不继承首批宣传中的训练时长。
- UFO 的[项目页](https://roboparty.github.io/UFO/)链接到[公开源码](https://github.com/Roboparty/UFO)，README 提供数据下载、smoke、FB / TeCH 训练、推理和部署路径。项目与数据入口细节见[既有归档](roboparty_ufo.md)。
- INTACT 的[上游](https://github.com/zju3dv/INTACT-JEPA)已发布训练/评测入口及权重链接；[RoboParty fork](https://github.com/Roboparty/INTACT-JEPA)仍为研究预览。开放状态按仓库分别判断，见[规范仓归档](intact-jepa.md)。

## 仓库复核（2026-10-27）

- 仓库最近提交 2026-10-21「Add P-BFM to Party OS roadmap」；README 的子项目表在 hhtools / MimicLite / UFO / INTACT-JEPA 之外新增 **I-BFM（`Roboparty/I-BFM-Code`）** 与 **P-BFM（`Roboparty/P-BFM`）**，归在“交互感知 Infra”层；“数据生成（generate）”仍标“即将开源”；路线图图片为 `assets/party-os-roadmap-v3.png`。
- 许可 GPL-3.0，README 声明子项目各自保留许可。

## 技术地图与子模块

- [party-os](../../wiki/entities/party-os.md)
- [roboparty-lab-party-os-technology-map](../../wiki/overview/roboparty-lab-party-os-technology-map.md)
- 后加入子模块：[paper-i-bfm](../../wiki/entities/paper-i-bfm.md)、[paper-p-bfm](../../wiki/entities/paper-p-bfm.md)、[paper-intact](../../wiki/entities/paper-intact.md)
- 子模块：[mimiclite](../../wiki/entities/mimiclite.md)、[roboparty-ufo](../../wiki/entities/roboparty-ufo.md)、[human-humanoid-tools](../../wiki/entities/human-humanoid-tools.md)

## 2026-11-21 官方 README 全文复核

- **项目层级：** 当前 `Projects` 表除 hhtools、MimicLite、UFO 外，新增 PartyMimic（model-based motion tracking）、I-BFM、P-BFM、INTACT-JEPA 以及 SADL（representation-learning loss）；旧 2026-10-27 表格是历史快照。
- **仍未开放：** 运动数据生成 `generate` 继续标注 `Coming soon`；VLA / Agentic Humanoids 是 Roadmap 方向，README 未证明已有通用成品可部署。
- **数据授权：** `Datasets` 表仅列上游来源及下载入口，README 明确写明 Party OS **不重新分发数据**，每个数据集和各子项目各自保留授权。
- **范围限制：** 本次通读仅指聚合仓官方 README，不意味着逐行阅读各子项目代码，也不等于运行复现。

## 2026-12-08 五方向路线与发布核对

- **原文：** [Party OS 官方简介](https://roboparty.com/documents/party-os?doc=introduction&lang=zh) · [实验室项目导航](https://lab.roboparty.com/zh/party-os) · [固定版中文 README](https://github.com/Roboparty/Party_OS/blob/9e92119597fa07a3a479781f5dc00ffc6a36e092/README_zh.md) · [固定版中文路线图](https://github.com/Roboparty/Party_OS/blob/9e92119597fa07a3a479781f5dc00ffc6a36e092/assets/party-os-roadmap-zh.svg)。
- **源码：** [路线图生成器](https://github.com/Roboparty/Party_OS/blob/9e92119597fa07a3a479781f5dc00ffc6a36e092/scripts/build_roadmap.py)。提交 `9e92119597fa07a3a479781f5dc00ffc6a36e092` 把中英文路线写在同一脚本中；默认每种语言先写 SVG，再通过 Playwright 输出 PNG。实际执行 `--svg-only`，输出两张 SVG，均与仓内版本一致；未运行 PNG 渲染或机器人代码。
- **对应关系：** 图中硬件起点后接五方向：底层运控、交互感知、全身操作、Agentic Humanoid、Agentic RSI System。官方仓库版的运控卡片已明确标注 RoboHome 和 PartyMimic；用户示意图用于识别主题，不作为发布日期或发布状态证据。官方介绍与仓库索引的分类粒度不同，例如 I-BFM / P-BFM 在仓库项目表归到交互感知。
- **发布事实：** [RoboHome 官方仓库](https://github.com/Roboparty/RoboHome)记录 2026-12-01 开放场景生成代码；见 [RoboHome 固定版本核对](roboparty-robohome.md)。不能由此推断论文全量轨迹与专家流水线已开放。Agentic Humanoid 与 Agentic RSI 是路线方向，仓库未提供其统一运行入口。
- **许可：** 聚合仓 GPL-3.0 不覆盖子项目或上游资产；数据表为索引，不是数据再分发。
