# Redis Client-side Caching Reference：追踪、失效与竞争

> 来源归档（ingest）

- **来源：** <https://redis.io/docs/latest/develop/reference/client-side-caching/>
- **入库日期：** 2026-12-12
- **通读：** 已完成
- **核对范围：** 通读官方 client-side caching reference 主文，含 Tracking 两种模式、双连接、OPTIN/OPTOUT、NOLOOP、竞态、断连及资源上限。

## 核对笔记

- 默认 Tracking 按读取跟踪潜在缓存者；广播模式按键名前缀发失效消息，不使用按键失效表，可能带来无用通知。
- 双连接允许失效消息先于旧 GET 回包到达，客户端应用待完成占位或等价代际机制，不能事后无条件写入回包。失效通道掉线要清空客户端缓存。
- 指南讨论的是 Redis 数据变动驱动的客户端缓存失效，不承诺外部 SQL 与 Redis 间原子、应用级强一致，或缓存负载治理。

## 对 wiki 的映射

- [cache-consistency-pitfalls](../../wiki/concepts/cache-consistency-pitfalls.md)
