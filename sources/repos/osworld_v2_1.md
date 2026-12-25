# OSWorld 2.1 官方实现与不可变版本

- **仓库：** [xlang-ai/OSWorld-V2](https://github.com/xlang-ai/OSWorld-V2)
- **官方发布：** [osworld-v2.1](https://github.com/xlang-ai/OSWorld-V2/releases/tag/osworld-v2.1)（2026-09-16 17:43 UTC，tag tree commit 3d778a3c9a34a079316f70df023b166700445792）。
- **版本清单：** [manifest](https://github.com/xlang-ai/OSWorld-V2/blob/osworld-v2.1/benchmark_releases/osworld-v2.1.json) · [指南](https://github.com/xlang-ai/OSWorld-V2/blob/osworld-v2.1/docs/PUBLIC_EVALUATION_GUIDELINE_v2.1.md)
- **许可：** Apache-2.0（根 LICENSE）；第三方桌面应用、数据和资产另计。
- **核读范围：** release notes、版本清单、README 版本/环境/评测段、公有部署指南运行段；按 Git blob SHA1 验证下载 README、LICENSE、manifest、manifest README、task hashes、offline 清单、两下载器、Claude runner、环境及 single runner 11 个文件。5 个 Python AST 解析通过，实际源码纯函数解析 tasks/assets 版本并验证过滤规则。
- **通读：** 已完成
- **阅读边界：** 发布说明和关键实现路径已核对；gated 题目/完整素材不具备匿名访问，不声称下载复现 108 题
- **入库日期：** 2026-12-25

## 版本边界与检查

| 组件 | 固定引用 |
|---|---|
| 任务 Python | [xlangai/osworld_v2_tasks](https://huggingface.co/datasets/xlangai/osworld_v2_tasks) tag osworld-v2.1 / 0a1aadad95aa79b00b3783e717d865089ab06e26 |
| 完整资产 | [xlangai/osworld_v2_assets_gated](https://huggingface.co/datasets/xlangai/osworld_v2_assets_gated) tag osworld-v2.1 / 384b3834faba5700a7b589e6cc181490c9808949 |
| 公共运行资产 | xlangai/osworld_v2_assets / 3a140a3df8f351b22bb5b9526846f078e738777f；不是全部资产 |
| 仿真网站 | [Task-Web/OSWorld-web](https://github.com/Task-Web/OSWorld-web/tree/osworld-v2.1) / 60c89fe6a8ed934668619d8d26132848239eb8ee，官方称 25 子模块已锁定 |
| AWS | us-east-1 ami-01017272139e01feb（1920×1080），Ubuntu 22.04.3 x86_64 |
| Docker | [xlangai/v2-image](https://huggingface.co/datasets/xlangai/v2-image) / 6e16459a2feb5a8f1ed65babcfe7a2a6205d049d，14,891,811,084 字节 zip；runtime digest 0e6497a9… |

实际重算代码仓库任务哈希表 SHA256 = c54d428329be5ca72742a6becd49ee83cf739df5dea429bba182e1f3f21badfb，与发布清单一致；108 个条目齐全，offline JSON 82 个编号。发布方说明 HF 自有 hash manifest 68 个条目旧版，代码仓库重新生成正确列表。这里没有读取受限 task bytes，不能宣称重算每题哈希。

发布方报告 326 测试通过、108 题文件完整性核对、AWS Task054 smoke；Task029 原始 setup 仍可能 120 秒超时，修复不在此 tag。Docker 镜像完整性已查但未启动 KVM guest；未全量跑 agent、未验证托管站点部署或 AWS/Docker 等价。

## 运行流程

`scripts/tools/download_osworld_v2_tasks.py` / assets downloader 读取 release 选择固定 repo/tag；官方任务类为 gated；本地设 OSWORLD_FILE_BASE_URL 使用完整资产。网站须自行部署对应 tag 并设置 WEBSITE_HOST_SUFFIX。

`scripts/python/run_multienv_claude.py` 从任务队列调用 `lib_run_single.run_single_example`；它 reset agent 与 env，并取 screenshot，循环 `agent.predict(instruction, obs)` → 多个 action 各自 `env.step`。无 action 作为 ASK_USER 路径，使用模拟用户回复后继续。每轮 step 计数一次，多个 action 可在一轮内执行；env.step 的即时 reward 为 0，占位，最终 `env.evaluate()` 读取 task 自己的评估或内置 evaluator，持久化结果、轨迹及录像。可选中途评估不等同最终得分，多阶段任务走另一分支。源码实际核读，不是云端运行结果。

对应 [OSWorld 2.0 / 2.1](../../wiki/entities/paper-osworld-v2.md)。
