# SteerWBC 官方浏览器推理仓

- **仓库：** <https://github.com/SteerWBC/steerwbc.github.io>
- **固定提交：** `fd8d09f8183f2917de217dda88df8003d257768f`
- **通读：** 已完成
- **核对范围：** Git tree 409 路径、controller.js/config.json/sim-worker.js 核心输入输出与执行路径、playground.js 和 scenarios.js 入口、policy.onnx、第三方 notices；核心下载文件逐 blob 比对。未通读第三方 vendored 运行时源码或全部媒体资源，不是训练仓。无项目级 LICENSE。
- **核验日期：** 2026-12-25

官网浏览器：worker 读取 MuJoCo、构造参考和状态 → controller.inputs → 3 tensors → ONNX Runtime WASM → accept → 四次 substep → mj_step。此入库实测 CPU 的 ten mask 单步输出有限值以及输入包装，不实测任务成功率。实际调用和向量索引见 [知识节点](../../wiki/entities/paper-steerwbc.md)；[官网归档](../sites/steerwbc.md)；[论文](../papers/steerwbc-arxiv-2612-40660.md)。

## 2026-12-27 更新检查

网页仓 HEAD `23bca441ec3575d9cfc752db73c3d1ed71c812d7`，模型、controller、config、scenarios 与已核验固定版本的 Git blob SHA 相同；改变资源 pack、worker、playground 和加载侧。新 worker/playground Node 语法检查通过，仍有四子步；未做更新版闭环重测。主研究仓 [zhangjingze21/SteerWBC](https://github.com/zhangjingze21/SteerWBC) 当前仅 README，明确待接受后提供训练与真机部署。
