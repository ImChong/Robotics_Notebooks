# Tesla Optimus Gen 3 官方公开动态与专利证据（2026-12-31）

- **类型：** 官方社交发布、专利与权威报道交叉核查归档
- **核查日期：** 2027-01-01
- **主要来源：** `@Tesla`、`@aelluswamy`、`@_ankurdeka_`、`@aminsung` X 原帖，USPTO 专利公开 `US20260310299A1`，以及 *Humanoids Daily* 2026-12-31 / 2027-01-01 现场/汇总报道。
- **开源状态：** **未开源** — 截至 2027-01-01，官方未公布 Optimus Gen 3 代码、权重、数据集或技术规格书。
- **核对范围：** 通过 `publish.twitter.com/oembed` 核实 7 条 X 原帖全文/摘要（视频画面本身未逐帧观看）；直接抓取 Google Patents 核实 `US20260310299A1` 元数据与摘要；直接阅读 *Humanoids Daily* 两篇报道（2026-12-31 / 2027-01-01）。`tesla.com/careers` 与 `tesla.com/AI` 对 `curl` 返回 HTTP 403，招聘岗位描述仅通过搜索索引核对标题与职责要点；Q2/Q3 2026 财报电话会与 2026-12-03 股东大会未直读完整逐字稿。
- **通读：** 已完成

## 官方 X 发布（2026-12-31 至 2027-01-01，oEmbed 核实）

| 日期 | 发布账号 | 链接 | 已核实核心内容 |
|---|---|---|---|
| 2026-12-31 | `@Tesla` | <https://x.com/Tesla/status/2138675713834365309> | 首支 Optimus Gen 3 公开视频；宣称 *"Everything you see is autonomous & no teleop, running fully based on the cameras & the AI compute on the bot itself."* |
| 2026-12-31 | `@Tesla` | <https://x.com/Tesla/status/2138683271575994818> | 约 3 分钟无配文 1v1 足球视频（*Humanoids Daily* 记为 Optimus A 4–1 Optimus B，未见明显剪辑）。 |
| 2026-12-31 | `@aelluswamy` | <https://x.com/aelluswamy/status/2138713381699715213> | 称 Gen 3 在躯干与手部拥有明显更多自由度，且从设计上考虑大规模制造（未给具体数字）。 |
| 2026-12-31 | `@aelluswamy` | <https://x.com/aelluswamy/status/2138715180796174684> | 称机器人内部 AI 实时生成动作（而非像素），最新检查点可连续踢球 1 小时以上。 |
| 2026-12-31 | `@_ankurdeka_` | <https://x.com/_ankurdeka_/status/2138753946814722353> | 称在 `@Tesla_Optimus` 机载网络上训练全自主「视觉 + 触觉」端到端全身控制，完成 **旋下螺母（unscrew a nut）**。 |
| 2026-12-31 | `@aminsung` | <https://x.com/aminsung/status/2138695574652326050> | 曾多次赢得 RoboCup 的团队成员感慨人形足球进步。 |
| 2027-01-01 | `@aelluswamy` | <https://x.com/aelluswamy/status/2138922253752602709> | 回应社交平台「人穿皮套」质疑，称其为「最好的夸奖」。 |

## 专利证据（Google Patents 直接抓取）

- **公开号：** [`US20260310299A1`](https://patents.google.com/patent/US20260310299A1/en)
- **标题：** *Three-dimensional soft compliant array tactile sensor with multi-modal sensing and scalable manufacturing methods*
- **申请人：** Tesla Inc.
- **关键日期：** 优先权 `2025-04-04` · 申请 `2025-09-11` · 公开 `2026-10-08`
- **摘要要点：** 披露三维柔性顺应阵列触觉传感器及其可规模化制造方法——在柔性基材上定义导电区域形成像素阵列，结合可压缩/介电中间层实现多模态接触与压力感知，支持曲面（指尖、拇指、手掌）热成型与批量贴合。

## 报道与招聘证据边界（未直读原始页）

- **报道核验：**
  - *Humanoids Daily*（2026-12-31）：<https://www.humanoidsdaily.com/news/tesla-reveals-optimus-gen-3-video-soccer> — 确认外观为香槟色胸臂 + 黑色关节包覆；工程师 Philip（室外球场与无外部传感器说明）、Sahil（Optimus Academy 抓落苹果后重调站位恢复）、Julian（货架分拣）；并强调视频未公布身高、体重、速度、负载、执行器数、价格与交付日，且片尾标注 *"a product that is not currently available for sale"*；自主无遥操作声明尚未被独立第三方验证。
  - *Humanoids Daily*（2027-01-01）：<https://www.humanoidsdaily.com/news/tesla-optimus-gen-3-humans-in-suits-reactions> — 确认 Julian Ibarz 将 3 分钟足球赛描述为 "uncut"、不充电且全部计算在机载；再次标注无遥操作声明未经独立验证。
- **招聘岗位线索（HTTP 403，经检索索引确认岗位存在）：** `Manufacturing Technology Development Engineer, Optimus Hand`（明写 *tendon-driven mechanism*）、`Robotics Mechanical Design Engineer, Hand, Optimus`、`SI Engineer, Vision & Foundation Models, Optimus`、`Systems Engineer, Optimus Robot Design Validation`、`Process Engineer / Technician, Optimus Academy`。

## 对 wiki 的映射

- [Tesla Optimus](../../wiki/entities/tesla-optimus.md)
- [具身纪元公众号解读归档](../blogs/wechat_embodied_epoch_optimus_gen3_2027-01-01.md)
