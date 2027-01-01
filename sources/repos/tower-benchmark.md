# TOWER 官方代码
- **类型：** repo
- **URL：** https://github.com/tower-benchmark/TOWER
- **核对版本：** c9f378641f3f64173ea4f2ba7dd00785149516ff
- **许可：** Apache-2.0；资产CC BY4.0与第三方许可另列
- **核对范围：** README、public runtime/reproduction/metrics 文档、paper_metrics README、metrics.py、protocol.py 和测试入口、public protocol/validation JSON；没有逐文件通读完整GPU运行环境和全部评分检测器。论文标签聚合独立于自动轨迹评分。
- **通读：** 未完成（以上聚合核心已核读，未通读整个仓库）
- **本地验证：** python -m reproduction.paper_metrics verify 返回 1.1.1/10 文件通过；pytest reproduction/paper_metrics/tests 在 Python3.12 环境运行32通过（1依赖弃用警告）；仅 CPU 公式、模板/协议和输入约束回归，不复现论文真实数据或GPU轨迹。
- **执行链：** paper_metrics CLI ingest episode CSV → validate unique identity/evidence, planned counts, final labels, 10 valid per group → aggregate s/g/p/d → cross-domain Pearson/CCC/MMRV、pooled ODR；缺失字段不可按零或完整案例删去。原始人类标签和模型未公开，不能重新生成论文表。
- **公开评估：** benchmark 2026.11.1、600场景、Isaac Sim6.1 GPU、物理400Hz、控制10Hz、图像320×240@30Hz、预测32执行16；每任务40–404秒；自动规则 bench-2026.11；不等于论文120Hz物理/420秒/人类标签。XPolicyLab WS外部策略、固定资产清单、逐场景输出。公开代码版本为开发版，未打包权重或完整论文哈希数据。
