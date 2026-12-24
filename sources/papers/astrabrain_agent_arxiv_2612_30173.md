# AstraBrain-Agent: Real-Time Agentic Robotics for Concurrent Human Interaction and Standing Roles

- **论文：** <https://arxiv.org/abs/2612.30173>
- **全文：** <https://arxiv.org/pdf/2612.30173v1> · <https://arxiv.org/html/2612.30173v1>
- **版本：** v1（2026-12-18），21 页
- **作者：** Wei Wang、Xinchen Yu、Junchen Zhu、Chunze Lin、Qing Luan、Li Yi
- **机构：** 银河通用（Galbot）、清华大学（Tsinghua University）
- **官方产品页：** <https://galbot.com/et1/>（本体产品定位，不是论文实现仓）
- **代码和数据：** 2026-12-24 核查 arXiv、HF 论文页、公开 GitHub 和官方入口，未见论文运行框架、脚本测试套件或评测轨迹的公开可执行资源。
- **核对范围：** PDF 全文 pp.1–21、§1–7、图 1–6、表 1–7、参考文献；没有另列附录。对照 arXiv HTML 目录、Galbot 官方 ET1 产品页。未执行机器人硬件、未复现实验。产品页列 ET1 身高 1,250 mm、带电池 32 kg、标准版 26 DoF、专业/旗舰版 26+12 DoF；这些是产品规格，不是论文动作接口、控制频率或本篇统一测试配置。
- **通读：** 已完成

## 原文要点与映射

- §2–3：并发实时交互与持续职责的双速率 runtime，五项不变量涵盖唯一输出授权、物理执行阶段区分、时效与游标、显式缺口的有界状态、故障隔离。Context OS 通过有界追加日志、投影、一致快照和纯选择器记录每项来源；单次音频播放入口由 Output Arbiter 管理可撤销租约，接收用户说话时先撤销旧租约，等待停止确认再启新流。
- §4–5：S1 可通过非阻塞工具转交长期目标；S2 由事件触发。Task Brief、Initiative Turn、Atomic Capability 分别承担前台说明、主动交互和确定性能力调用。角色能力约束为本体、角色、场地集合交集；观察、工具回执和事实账本分离。ET1、G1、G3 profile 扩展并不意味着三种本体均通过同一真机测试。
- §6：边缘设备 8h 等效加速负载 423,531 事件，RSS 712→68 MiB；2h 实时 105,878 事件无丢弃/缺口。真实机器人记录回放 24 案例、1,096 感知调用，含 13 个机器人举手场景；省略自行动证据误判 6–7 个。20 条配对普通语句在非暂停 ET1 MuJoCo 测试，活跃/空闲首响应中位数 495/499ms，配对差中位 −188ms（与两个边际中位数相减不同）。指导消融是脚本场景，不应写成真实搬运成功率。
- §6.4、§7：三轴盲测（120 主动社交场景、至少 30 最小配对，持续职责和中途扰动）是计划协议，未完成对 ReAct 的统一比较。运动学行走与手臂交接试验限于 MuJoCo；物理控制器的进一步接入、VLA 操作与门控递归改进均属展望。

- 对 wiki 的映射：[AstraBrain-Agent 论文详情](../../wiki/entities/paper-astrabrain-agent.md)。
