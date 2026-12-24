# NVIDIA Auto Ontology Eval 官方评测工具

- **官方仓库：** https://github.com/NVIDIA/auto-ontology-eval
- **机构：** 英伟达（NVIDIA）
- **版本：** [c970aba7106b4c7386f0df1fbaa8a0a9b748834c](https://github.com/NVIDIA/auto-ontology-eval/tree/c970aba7106b4c7386f0df1fbaa8a0a9b748834c)，该仓库 pyproject 钉住 Auto Ontology 服务 [1dd8c6ba3568eae46686909baeaa2351201dc20a](https://github.com/NVIDIA/auto-ontology/tree/1dd8c6ba3568eae46686909baeaa2351201dc20a)，不同于当前主仓库核对版本。
- **许可：** Apache-2.0；Wide World Importers 和 BEAVER 评测参考代码有独立 MIT 通知，数据/模型使用条款另核对。
- **核对日期：** 2026-12-24
- **核对范围：** 完整官方 README、resources_servers/README、实际入口 main.py、pyproject、exec_match.py 评分函数与 compare.py 对照汇总、BIRD-Interact README 的任务协议及数据前提；未运行模型/评测库或取得需单独申请的 ground truth。
- **通读：** 已完成

## 原始入口与对照条件

- [README](https://github.com/NVIDIA/auto-ontology-eval/blob/c970aba7106b4c7386f0df1fbaa8a0a9b748834c/README.md)
- [NeMo Gym 双组评测](https://github.com/NVIDIA/auto-ontology-eval/blob/c970aba7106b4c7386f0df1fbaa8a0a9b748834c/resources_servers/README.md)
- [可执行入口](https://github.com/NVIDIA/auto-ontology-eval/blob/c970aba7106b4c7386f0df1fbaa8a0a9b748834c/main.py)、[评分器](https://github.com/NVIDIA/auto-ontology-eval/blob/c970aba7106b4c7386f0df1fbaa8a0a9b748834c/auto_ontology_eval/gym/exec_match.py)、[组间比较](https://github.com/NVIDIA/auto-ontology-eval/blob/c970aba7106b4c7386f0df1fbaa8a0a9b748834c/auto_ontology_eval/gym/compare.py)
- [BIRD-Interact 区别](https://github.com/NVIDIA/auto-ontology-eval/blob/c970aba7106b4c7386f0df1fbaa8a0a9b748834c/scripts/bird_interact/README.md)

`uv run python main.py --database-name wideworldimporters` 为官方 WWI 双组入口：先 ingest、compile，再用同一题目与数据库执行 schema-only/control 和 ontology/treatment 两组。两组一个是单次无工具提示，另一个是工具型推理循环，故测的是 **系统整体增益**，不是严格排除搜索、调用预算等因素后的本体组件独立因果效果。比较脚本使用共同任务、可评分 gold、输出 gained/lost；缺失结果或故障率超过 5% 默认拒绝发布汇总。BEAVER 的空 gold 可把空/错误预测计作匹配，要同时看 nonempty-gold 指标；BIRD 使用无序结果集合匹配。BIRD-Interact 是另一路径，仅 a-Interact 查询类别，多轮跟进与 coin budget，需要外部 GT/测试用例，不包含管理类任务。

- [主实现归档](nvidia-auto-ontology.md)
- [知识节点](../../wiki/entities/nvidia-auto-ontology.md)
