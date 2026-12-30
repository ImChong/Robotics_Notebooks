# GenericAgent 官方源码及评测材料

- **链接：** <https://github.com/lsdefine/GenericAgent>，固定 dfea171a022e142b5300e21be4332d1432600fde
- **复现仓：** <https://github.com/JinyiHan99/GA-Technical-Report>，固定 feb354a5d79a711fa8f6392462a36ead88a13cfe
- **核对范围：** 主仓双语 README、MIT LICENSE、pyproject、安装文档、目录，以及 agent_loop.py、agentmain.py、ga.py、llmcore.py 的入口/调度/记忆/裁剪相关实现；复现仓 README、六个 benchmark 目录 README、web_browsing/data.py。未安装、运行真实工具/连接账号/调用 LLM。
- **通读：** 已完成
- **核对日期：** 2026-12-30

## 代码与实际运行边界

| 入口 | 核对 |
|---|---|
| GenericAgent.run | 构造 handler，调用 agent_runner_loop |
| agent_runner_loop | 调用 client.chat、解析 tool calls、BaseHandler.dispatch，收集 StepOutcome、调用 turn_end_callback；退出为 CURRENT_TASK_DONE、EXITED、MAX_TURNS_EXCEEDED |
| ga.py | do_start_long_term_update 引导筛选已验证长期经验，少于10轮拒绝；L1_LIMIT=5000 字符，工作锚 W=30，history 奇数轮附加 |
| llmcore.py | trim_messages_history cap=context_win×3，目标默认60%，间隔默认7轮，保留前缀及至少部分近期消息；非计数器硬保证 |
| 评测资料 | 五长程、11简单任务有定义/grader，不含历史输出及 token trace；公开22网页任务实际 data.py，Custom Tasks 22不分发 |

独立测试：在内存提取原 agent_loop.py 所需类/函数，模拟模型和无副作用 echo handler，四断言（两轮调度、结果传递、完成退出、未知工具反馈）通过。未启动真实 Agent。使用 AST literal_eval 读取原公开网页数据，匹配0.600/0.200及0.83335/0.72223，token均值分别471368.6/1313400.5及184512.833/706594.5；平均运行时间 GA 251.69/178.175s vs OC217.18/162.958s，因此 token 优势未保证省时间。OpenClaw 数据注明 best across runs，比较选择口径需保留。未发现复现资料仓根 LICENSE，基准数据/模型授权另核对。

- [wiki 节点](../../wiki/entities/paper-genericagent.md)
