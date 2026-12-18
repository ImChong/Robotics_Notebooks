# Graph Search with Dijkstra and A* 一手资料归档

- **原文：** [作者或项目维护方资料](https://modernrobotics.northwestern.edu/nu-gm-book-resource/10-2-4-graph-search/)
- **核对范围：** Lynch/Park 官方 10.2.4 Graph Search 文字讲解全文，核对 OPEN、CLOSED、父节点、样例和 h=0 的 Dijkstra 特例；使用一致启发式时可沿用教材的 CLOSED 判定。
- **通读：** 已完成

Dijkstra 按已付代价 g 排队；A* 按 g+h 排队，约束启发式低估剩余代价，并在需要时重新打开节点；一致启发式下可避免已扩展节点重开。

对 wiki 的映射：[Dijkstra 与 A* 图搜索](../../wiki/methods/graph-search-dijkstra-astar.md)。

## 全文复核

教材例中第一次在 OPEN 发现目标的代价为 32，继续展开后先取出代价 30 的目标。不要在首次生成目标节点就返回；开放集合空仅意味着当前图无路。
