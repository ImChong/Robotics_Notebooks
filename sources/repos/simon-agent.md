# SIMON-Agent 官方实现入口核查

- **类型：** repo（项目页已列入口，公开状态待核实）
- **官方入口：** [SIMON-Agent](https://github.com/amazon-far/SIMON-Agent) · [HERO-S 模型合集](https://huggingface.co/collections/Amazon-FAR/simon)
- **论文与项目页：** [arXiv v1 归档](../papers/simon_arxiv_2612_35514.md) · [项目页归档](../sites/simon-agentic-humanoid-project.md)
- **对应节点：** [SIMON](../../wiki/entities/paper-simon-agentic-humanoid.md)

## 公开可访问性（2026-12-23 10:02–10:05，UTC+08:00）

| 核查项 | 实测 |
|---|---|
| Code | 访客 Chrome 与匿名 HTTP 均为 404，同一仓库的 `gh api` 请求也返回 404。另一次匿名 API 请求因速率上限返回 403。无法读取 README、文件树、许可或提交版本。 |
| HERO-S | 访客 Chrome 与匿名 HTTP 的网络响应为 401，Chrome 显示 Hugging Face 的 404 错误页。无法查看合集中的权重或推理文件。 |
| 数据 | 项目页的公开 Hugging Face 媒体入口返回 200，链接用于演示影片。未找到论文训练轨迹集的公开下载入口。 |

论文 v1 图 4(a) 节录了 `run_requests.py`，附录 F-I 描述了备选选择、构造参考和物理验证。完整代码和依赖仍无法取得，启动命令、模块调用与端到端复现均待核实。当前只记录入口响应，仓库是否私有以及权重是否待发布仍未确认。
