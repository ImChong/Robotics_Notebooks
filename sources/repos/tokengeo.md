# TokenGeo · 官方仓库一手资料

- **仓库：** [YQtang04/TokenGeo](https://github.com/YQtang04/TokenGeo)
- **核对提交：** [cd66370955387a5e407babdc6a3f3b961f072067](https://github.com/YQtang04/TokenGeo/tree/cd66370955387a5e407babdc6a3f3b961f072067)
- **核对日期：** 2026-12-24
- **许可证：** 仓库声明 Apache-2.0；提交内 LICENSE 为简化文本，外部 VGGT、DINOv3 权重及数据的授权须分别核对。
- **核对范围：** README、LICENSE、requirements、配置，数据清单、BEV 生成及离线检索评测入口，几何、特征、匹配与指标实现，以及核心单元测试。
- **通读：** 已完成
- **阅读边界：** 以上可见文件；外部依赖源码及权重未纳入本仓库，未验证兼容性和运行结果。

| 源码证据 | 作用 |
|---|---|
| [README](https://github.com/YQtang04/TokenGeo/blob/cd66370955387a5e407babdc6a3f3b961f072067/README.md) | 安装、数据集、实验与引用说明 |
| [评估入口](https://github.com/YQtang04/TokenGeo/blob/cd66370955387a5e407babdc6a3f3b961f072067/scripts/02_evaluate_retrieval.py) | 离线图库排序、评测输出 |
| [匹配实现](https://github.com/YQtang04/TokenGeo/blob/cd66370955387a5e407babdc6a3f3b961f072067/tokengeo/matching/core.py) | 局部特征差分、互选、邻域一致性及聚合 |
| [指标实现](https://github.com/YQtang04/TokenGeo/blob/cd66370955387a5e407babdc6a3f3b961f072067/tokengeo/eval/metrics.py) | Recall@K、AP、参考图块中心距离 |
| [测试](https://github.com/YQtang04/TokenGeo/blob/cd66370955387a5e407babdc6a3f3b961f072067/tests/test_tokengeo_core.py) | 合成特征和检索指标测试 |

仓库提供方法实现，并非仅 README；未见独立 TokenGeo 权重发布、完整论文补充附录或原始评测输出。依赖清单不含实际 VGGT、DINOv3 外部源码，需另取且核查接口；源码审查不能替代环境运行。当前环境无 PyTorch/OpenCV，未运行上游测试、权重推理或任何定位系统。仅核对学术离线图像检索任务。

- [论文归档](../papers/tokengeo_arxiv_2612_25006.md)
- [知识库详情](../../wiki/entities/paper-tokengeo.md)
