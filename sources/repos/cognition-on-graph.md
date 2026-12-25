# CoG 官方代码与评测输入

- **仓库：** <https://github.com/zhougengxian/CoG>
- **固定提交：** [2c6337be1612c85eed7f66f518c29750de5c5057](https://github.com/zhougengxian/CoG/tree/2c6337be1612c85eed7f66f518c29750de5c5057)，Apache-2.0
- **数据：** [HF 固定修订 a66624cb7af341c2545d23da160098c32345a461](https://huggingface.co/datasets/zhougengxian/CoG-Evaluation-Data/tree/a66624cb7af341c2545d23da160098c32345a461)
- **通读：** 已完成
- **核对范围：** 官方 README、CoG/Wikidata/eval README、目录树、main/plan/kg/entity_link/wiki/table/fullsection/think/synthesis/recover/answer/eval/utils/db_deploy/server/vector-index 核心执行与参数，共17个Python文件 AST。HF公开数据卡、SOURCES、manifest及一份原始 QALD JSON 实际读取并核对 333 条、字段及SHA256 与manifest一致；七主配置计5174题、四个辅助entity配置。未下载全量 Wikidata/模型/数据，未调用LLM服务或预处理Redis。
- **核验日期：** 2026-12-25

## 运行与边界

通过本地/授权LLM API、Wikidata多server Redis与向量索引、实时Wikipedia进行检索；README建议500GB+存储和500GB+ RAM处理大图，FAISS默认IVFPQ（nlist16384、m32、nbits8），附录约10GB只是索引存储，不等于实际部署内存。KG检索由server的向量模型处理，正文Qwen3-Embedding-4B；CoG文本默认BAAI/bge-m3。依赖数据各自许可，集合无统一许可证，SOURCES逐个列原始项目与许可边界（CWQ的GPL条款措辞软件，不推导数据可商用）。

`main.py:run_full_workflow` 的每轮对 paired query/anchor 先执行KG再Wikipedia（默认with_tables，section_chunks=3），实际串行循环；首次计划是生成+精炼两次，判断后更新Notebook/Pool或保留Notebook恢复；到最大轮或模块失败存在 conclusion 与直接参数化回答 fallback，不能默认输出有引用。可选并行wiki模块存在但默认 main 流程对每对查询串行。

本地以 AST 提取原版纯函数做7个断言：输入计划长度匹配/不匹配、三态判断的规范化与非法状态拒绝、EM双向子串与空串拒绝。源码校验和数据读取通过不表示QA benchmark复现。默认 `flush_redis` 是显式配置且会清数据库，真实部署不得对共享数据库使用该选项。

[知识页](../../wiki/entities/paper-cognition-on-graph.md)；[论文](../papers/cognition-on-graph-arxiv-2609-12791.md)。
