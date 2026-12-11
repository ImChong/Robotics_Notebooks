# PostgreSQL 18 §13.2: Transaction Isolation

> 来源归档（ingest）

- **来源：** <https://www.postgresql.org/docs/18/transaction-iso.html>
- **入库日期：** 2026-12-12
- **通读：** 已完成
- **核对范围：** 通读 PostgreSQL 18 §13.2 主文、表 13.1 与三个隔离级别的小节；是 PostgreSQL 实现，不代表读过 SQL 标准全文，不替代其他数据库的实现文档。

## 核对笔记

- PostgreSQL 默认 Read Committed，普通 SELECT 的快照按语句取，连续查询可见不同已提交结果；Read Uncommitted 在该实现下等同 Read Committed。
- Repeatable Read 从事务内第一条非事务控制语句建立稳定快照，在 PostgreSQL 中防幻读但并非可串行化。SSI 在快照隔离基础上检测序列化异常。
- 捕捉 40001 后重试整个事务。不可把失败事务内读取结果提前提供给下游；外部副作用需要额外幂等策略。

## 对 wiki 的映射

- [database-fundamentals](../../wiki/concepts/database-fundamentals.md)
