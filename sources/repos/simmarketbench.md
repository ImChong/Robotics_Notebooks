# SimMarketBench 官方技术报告、评测协议与源码归档

- **原文：** <https://github.com/TalkingData/SimMarketBench/tree/376877e5d38201b162f9b5f0ad98783e5f4736e6>
- **机构：** 北京腾云天下科技有限公司（TalkingData）
- **发布：** 中文技术报告 2026-12-24，任务基线 RC6、评分协议 v0.5；核查于 2026-12-30
- **许可：** MIT，Copyright 2026 TalkingData
- **技术报告：** [全文](https://github.com/TalkingData/SimMarketBench/blob/376877e5d38201b162f9b5f0ad98783e5f4736e6/docs/SimMarketBench_%E6%8A%80%E6%9C%AF%E6%8A%A5%E5%91%8A.md)
- **评分协议：** [全文](https://github.com/TalkingData/SimMarketBench/blob/376877e5d38201b162f9b5f0ad98783e5f4736e6/docs/SimMarketBench_%E6%B5%8B%E8%AF%84%E5%8D%8F%E8%AE%AE%E4%B8%8E%E8%AF%84%E5%88%86%E4%BD%93%E7%B3%BB.md)
- **实验、榜单、数据：** [程序模式](https://github.com/TalkingData/SimMarketBench/tree/376877e5d38201b162f9b5f0ad98783e5f4736e6/experiments/program)
- **核对范围：** 固定 HEAD 376877e5d38201b162f9b5f0ad98783e5f4736e6（GitHub tree API 5757 条含目录）；技术报告 775 行正文 §§1–7、7幅图图注、表格、参考文献，评分协议 117 行（含资金基数附录），中英文 README、实验 README、MIT LICENSE、任务注册表、评分和复算脚本、代表任务20的 program/interactive 入口及公共规则。实际下载 tasks/、evaluation/、runtime/、docs/、tests/、experiments/program/，未逐个通读数千个重复题包代码文件或所有策略全文；没有完整原始模型调用轨迹。
- **通读：** 已完成

## 机制与协议

20 项经营任务（8 类主体，单轮总计 527 决策步），有限期部分可观测环境。11 题净营业收益，9 题对照增量净贡献。共同市场初态与种子，规则驱动的顾客/同行会随行动改变，彼此不是 11 个模型同场对战。World 将零售 MarketEngine 或业务 CalendarMarket 与事件重放、到期履约和会计科目组合。七个经济子系统为宏观制度、经营竞争合作、注意力、群体偏好、需求、供给及渠道交易。

程序模式每题在 90 分钟内生成 Python 标准库 decide(observation)，单市场新进程，允许局内记忆且代码冻结、每市场不再调用 LLM；128 KiB 源码、256 MiB 地址空间，初始化/单次决策各 3 秒、整局累计 30 秒、禁网络和跨局文件。逐轮模式每轮 3600 秒，持续会话，写 action.json、两次确认并受同轮期限约束；尚无主实验榜单。调度端 Python 3.12、Harbor 0.27.0、Docker Compose；裁判 Linux ARM64/AMD64 Python 3.11.15。原生 ARM64 已验证代表任务20，AMD64 已构建但作者未在原生节点验证，模拟 AMD64 seccomp 失败属系统故障。

每局资金基数 C、结算 P 同单位人民币分，得分 100P/(|P|+C)，有效分为 (-100,100)，P=±C 时为±50。模型导致无效局 -100；系统故障、未知或缺失须补齐/审计，否则不排名。程序模式先市场平均再独立交卷平均；逐轮先同市场独立会话平均再市场平均；20题等权。题11和14资金基数是货盘成本或标准接触成本折算，不能解释成企业资本回报率。

## 原文结果和对照

11模型×20题×一份选定策略×30共享市场（600独立任务-种子组合、6600局），另外440局交卷检查不进排名。6580有效、20无效均在第04题资金约束失败；20份生成阶段超时但程序可执行，不能与20无效局混淆。218份来自 Benchmark 服务、2份本地 Harbor；27明确补跑、18未补跑、175未标注，24份输出上限未知；各接口最高推理档位不等计算预算。1114正、18零、5448负，正收益占有效局16.93%；304/600市场至少一策略正收益，296没有观察到正收益（非证明无解），144/220策略既有正又有负。Astra -2.342、M4 -10.860、Seed -12.145；Astra 225/600正收益、11/20题第一。配对 bootstrap 题内同下标、固定任务与程序、10000次种子20261223，Astra-M4 差8.518，95% [7.755,9.306]，55组探索性区间未多重校正，不估计重新生成程序波动。最高与次高分差38%来自题05；去掉它仍领先5.57。逐题剔除前三均保持。

制题校准 40组4540市场，3712至少一条已知盈利路径（事后择优，不是智能体胜率）；普通固定策略正收益率11.50–28.33%，路径覆盖率62.50–100%。固定广告费用48市场中结合到访反馈42次更高、平均824元（95%区间619–1026）；32模拟城市司机激励片区变化均导致次日报价变化；听众召回120市场反馈调整55更好/65更差、均差-457元（区间-1993至1152）。这些是制题者对照，不是模型成绩；参考程序与逐局校准记录没有公开。

## 源码与本地独立核验

- `evaluation/export.py::export/_export_archive` 验证注册表 manifest，冻结完整题包与市场种子；`evaluation.rank freeze/capture/rank` 固定计划、捕获结果、人工归因及排名。 `evaluation/score.py::market_score/official_score` 实现单局和完整计划评分。
- program: `evaluation/program_agent.py::ProgramAgent.run` 延长不了5400秒任务预算，按 monotonic 添加倒计时；任务20 `tests/verify.py::main` 校验裁判环境后调用私有 `benchmarks/episode_runner.py::grade_batch/grade`，每种子新建 Session、使用 StrategyProcess.decide、step、finish、写结果；`episode_task.py::Session` 通过 world.build_world 与 CalendarDefinition 推进28个经营轮及清算。
- interactive: 任务20 `run.py::main/aggregate` 启动 Harbor、每市场单会话；`episode_agent.py::InteractiveAgent` 使用 root 私有控制服务 `episode_live.py` 运行，每次确认动作后读取下一报表；先验数据、评分器与参测策略隔离。
- 复算入口 `experiments/program/analysis/annotate.py` 调用 audit.run 对账、核对全部220策略SHA256、600开盘摘要、6600逐局，生成配对区间和统计；render.py 生成图及HTML；verify.py 用 Decimal、频数重采样和源码行校验再核对。

实测（Python3.12 / NumPy2.3.5 / Markdown3.10.1 / BeautifulSoup4.14.3，CPU，未调用模型）：3856个 Python 文件 AST 通过；排名/评分19项与运行时题包3项 unittest 通过（初次 /tmp 不足，改临时目录后全部通过）；官方 annotate、render、verify 均正常退出，verify 通过6600分数/220策略/220逐题剔除排名/11区间/55配对区间/1320源码摘录/图表和链接；另独立 Decimal 6600逐局检查并重算11个模型排名一致。官方发布 SHA256SUMS 273/277 匹配，README、中文技术报告、render.py、verify.py 四项不匹配；生成 SHA256SUMS.generated 30/32 匹配，两份 HTML 不匹配。当前 HEAD 末次提交更新了报告/README 等，清单可能未同步但未断言原因。不可声称全资料字节级复现；数值与官方独立重算通过。无 Harbor/Docker/新模型策略执行，不能验证容器安全性、生成过程或现实盈利表现。

对应：[SimMarketBench](../../wiki/entities/simmarketbench.md)。
