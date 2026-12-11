# MLflow

> 官方仓库核对；早期 HMI 策展条目保留为检索线索。

- **标题：** MLflow
- **类型：** repo
- **技术路线分组：** 工程与实机部署
- **链接：** https://github.com/mlflow/mlflow
- **入库日期：** 2026-07-30
- **一句话说明：** 提供可自托管的实验记录、参数与工件追踪、模型注册和部署生命周期管理，当前生态也扩展到LLM与Agent；机器人团队可用其统一保存训练运行与候选模型，而不绑定单一云平台。
- **开源状态（据主表）：** 已开源（以官方仓库 README 为准）
- **策展入口：** [开源项目主表](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E5%BC%80%E6%BA%90%E9%A1%B9%E7%9B%AE%E4%B8%BB%E8%A1%A8.md)
- **沉淀到 wiki：** 是 → [`wiki/entities/mlflow.md`](../../wiki/entities/mlflow.md)

- **一手来源：** [mlflow/mlflow 固定版本](https://github.com/mlflow/mlflow/tree/c283622363470a75847a81fc336a054b6a540f5f)。
- **通读：** 已完成
- **核对范围：** 所列 README、许可和与页面时序直接相关的代码路径，未对整个仓库或依赖做审计。Apache-2.0。限定传统 ML Tracking 的服务器、注册和工件接口，不把现版 LLM tracing 或全部后端当作核查范围；静态核对了默认 Uvicorn/FastAPI 与显式替代服务器的区别。
- **核对路径：** [README.md](https://github.com/mlflow/mlflow/blob/c283622363470a75847a81fc336a054b6a540f5f/README.md)、[LICENSE.txt](https://github.com/mlflow/mlflow/blob/c283622363470a75847a81fc336a054b6a540f5f/LICENSE.txt)、[mlflow/cli/__init__.py](https://github.com/mlflow/mlflow/blob/c283622363470a75847a81fc336a054b6a540f5f/mlflow/cli/__init__.py)、[mlflow/server/__init__.py](https://github.com/mlflow/mlflow/blob/c283622363470a75847a81fc336a054b6a540f5f/mlflow/server/__init__.py)、[mlflow/server/handlers.py](https://github.com/mlflow/mlflow/blob/c283622363470a75847a81fc336a054b6a540f5f/mlflow/server/handlers.py)、[mlflow/tracking/fluent.py](https://github.com/mlflow/mlflow/blob/c283622363470a75847a81fc336a054b6a540f5f/mlflow/tracking/fluent.py)、[mlflow/tracking/_tracking_service/client.py](https://github.com/mlflow/mlflow/blob/c283622363470a75847a81fc336a054b6a540f5f/mlflow/tracking/_tracking_service/client.py)。
- **验证边界：** 仅静态检查；未运行外部程序、基准或机器。

## 为什么值得保留

主表将该项列为人形运动智能六条路线之一的工程/研究入口；本库为其建立独立详情节点，便于选型与交叉引用，而不镜像主表全文。

## 对 wiki 的映射

- [MLflow](../../wiki/entities/mlflow.md)
- [Humanoid Motion Intelligence](../../wiki/entities/humanoid-motion-intelligence.md)
