# RUA-Arena 官方源码、资产、公开结果

- **代码：** <https://github.com/xwzhang221/RUA-Arena>
- **固定提交：** 410856226df066fe5034f718f70858693899af8f
- **项目页：** <https://xwzhang221.github.io/RUA-Arena/>
- **论文：** <https://arxiv.org/abs/2612.37516>
- **资产：** <https://huggingface.co/datasets/XingwuZhang/RUA-Arena-Assets>
- **许可：** 仓库 Apache-2.0；HF 资产卡标 Apache-2.0 且保留上游资产许可。外部模型、资产与 harness 分别按来源许可。
- **核对范围：** README、全部六份 docs 主要指南与 CONTRIBUTING、源码树、cli.py、harness_api.py、custom_harness_template.py、metrics.py 聚合接口、compare_harnesses.py、reproduce_paper_tables.py、run_harness.py/agent_env.py 的重置/观测/动作/检查入口、manifest 与结果 JSON 输出、HF 资产卡全文；未逐行审计全部模拟器任务、感知服务和外部 harness，未运行外部模型或仿真。
- **通读：** 已完成

## 运行与验证

- `python3 -B -m rua_arena info`：本次实际返回版本5.9.3、30任务族、539布局、81 Dev及六轴分布；assets/models/external harness 不存在。
- `python3 -B -m rua_arena list-tasks`：实际列出 30 任务族、539实例。
- `python3 -B -m rua_arena reproduce-tables --table all`：本次实际打印汇总 JSON 的表格（主表、单/双臂、时间、消融）。这不是重新运行物理仿真或验证原始每步日志；公开 results 是成果汇总。
- `cli.py` 将 eval 路由至 run_harness；eval-custom 路由至 harness_api。后者加载 BaseHarness 子类和 manifest，Stage1 practice_episode → host check → after_practice_feedback，freeze_artifacts 计算 SHA256 并移除文件写权限，Stage2 act_episode → verify_frozen → host check，记录 JSONL/JSON。
- 可信自定义适配器 API 是本进程 Python 调用、直接接收 layout，权限与 hash 核验不构成完整的 OS 隔离审计。官方隔离由 codex_seal/agy_seal 及独立 server 构成；不能只跑模板就宣称达成防泄漏。此外自定义 SimClient.post 通过 HTTP header 传 host secret，而公开 agent_env.py 的检查路径读取 JSON body 的 host_secret；需以真实集成测试核验兼容性，不能仅根据文档保证。完整运行要求 Isaac Sim5.1、资产、基座 API、本体适配器与 RGB 派生感知模型（按需）。
- [manifest](https://github.com/xwzhang221/RUA-Arena/blob/410856226df066fe5034f718f70858693899af8f/manifests/public_v5.json)、[汇总结果](https://github.com/xwzhang221/RUA-Arena/tree/410856226df066fe5034f718f70858693899af8f/results) 固定版本。
- [论文原文归档](../papers/rua_arena_arxiv_2612_37516.md)
- [项目页归档](../sites/rua-arena-official.md)
