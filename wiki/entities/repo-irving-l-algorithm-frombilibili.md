---
type: entity
status: complete
project_id: repo-irving-l-algorithm-frombilibili
updated: '2026-12-10'
tags:
- repo
- github
summary: IRVING-L/Algorithm_fromBilibili 的独立仓库级详情；《数据结构与算法基础》（B站王卓老师公开课）配套学习笔记、C++ 代码片段与 XMind/FreeMind 思维导图合集。
code: https://github.com/IRVING-L/Algorithm_fromBilibili
repository_owner: IRVING-L
original:
- ../../sources/repos/repo-irving-l-algorithm-frombilibili.md
sources:
- ../../sources/repos/repo-irving-l-algorithm-frombilibili.md
related:
- ../methods/ai-benchmark-evaluation.md
- ../methods/engineering-simulation-workflow.md
---

# Algorithm_fromBilibili 仓库详情 | IRVING-L/Algorithm_fromBilibili

## 一句话定义

`IRVING-L/Algorithm_fromBilibili` 是学习者围绕 B 站青岛大学王卓老师《数据结构与算法基础》课程整理的中文学习笔记仓库，包含线性表、栈与队列、树、图、查找和排序等专题 Markdown 笔记及思维导图原文件。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| DFS | Depth-First Search | 深度优先搜索，用于二叉树遍历与图邻接表/邻接矩阵遍历笔记 |
| BFS | Breadth-First Search | 广度优先搜索，用于图遍历与二叉树层次遍历笔记 |
| ASL | Average Search Length | 平均查找长度，用于对比顺序查找、二分查找与分块查找效率 |
| BST | Binary Search Tree | 二叉排序树，涵盖递归查找与插入算法笔记 |

## 为什么重要

线性表、树、图与基础排序检索算法是机器人路径搜索（如 BFS/DFS、A* 队列与图表示）、空间划分及 C++ 内存指针管理的前置基石。该仓库将中文教材向的经典课程内容转化为清晰的 Markdown 伪代码/C++ 片段与多格式思维导图，适合配合视频课程做快速复习与概念梳理。

## 核心机制与资料入口

仓库根目录共包含 6 篇独立专题笔记与 1 个思维导图目录：

1. **线性与受限结构（`线性表.md`、`栈和队列.md`）**：对比顺序表与链表的存储密度和增删复杂度，给出 `SqList`、单/双向/循环链表、顺序栈 `SqStack`、链式栈 `LinkStack` 与顺序队列 `SqQueue` 的 C++ 结构体定义与操作片段。
2. **非线性结构（`二叉树.md`、`图.md`）**：给出先序/中序/后序递归遍历、非递归栈实现、层次遍历、二叉树深度与结点统计、哈夫曼树，以及基于邻接矩阵 `AMGraph` 与邻接表 `ALGraph` 的建图与遍历代码。
3. **查找与排序（`查找算法.md`、`排序.md`）**：梳理顺序/二分（迭代与递归）/二叉排序树查找，以及直接插入、折半插入、冒泡排序和快速排序实现。
4. **思维导图原档（`思维导图笔记/`）**：提供 `.mm`、`.pos` 与 `.xmind` 格式的课程知识结构导图。

### 知识组织流程

```mermaid
flowchart LR
    Linear["线性结构 (线性表 / 栈和队列)"] --> TreeGraph["非线性结构 (二叉树 / 图)"]
    TreeGraph --> Algo["检索与排序 (查找算法 / 排序)"]
    Algo --> Map["思维导图归档 (.xmind / .mm / .pos)"]
```

## 源码运行时序图

**不适用**：本仓库为数据结构课程学习笔记与思维导图归档（仅包含 Markdown 文档与 `.mm`/`.pos`/`.xmind` 导图文件），不含独立 `.cpp` 源文件、主函数工程或 CMake/Makefile 构建配置。

## 工程实践

- **代码片段需补全方可编译**：各 `.md` 文件中的函数以教学伪代码/局部片段为主（部分片段省略了 `ElemType`/`MAXSIZE` 头文件定义，且存在个别笔误，如 `二叉树.md` 中的引号/头文件缺失或 `图.md` 中的分号笔误），直接复制编译前需补全完整工程骨架并开启编译器检查。
- **外链图片与分支一致性**：部分笔记中的图片引用了作者早期 Gitee 仓库图床；工程实际开发建议优先使用 C++ STL 容器（`std::vector`、`std::list`、`std::stack`、`std::queue`）而非手写裸指针结构。

## 局限

- 本页基于固定提交 `9b0fb6ad1fda` 的全仓文件静态核对，未抽取文档内代码片段进行编译测试，也未打开二进制 `.xmind` 导图文件。
- 仓库未附带 `LICENSE` 文件，按默认版权规则仅限个人学习参考，二次分发需联系仓库作者确认许可。

## 关联页面

- [ai-benchmark-evaluation](../methods/ai-benchmark-evaluation.md)
- [engineering-simulation-workflow](../methods/engineering-simulation-workflow.md)

## 参考来源

- [上游 GitHub](https://github.com/IRVING-L/Algorithm_fromBilibili)
- [核对的 README](https://github.com/IRVING-L/Algorithm_fromBilibili/blob/9b0fb6ad1fda9c51dbe7bd7dc420ef3755deed97/README.md)
- [二叉树.md](https://github.com/IRVING-L/Algorithm_fromBilibili/blob/9b0fb6ad1fda9c51dbe7bd7dc420ef3755deed97/%E4%BA%8C%E5%8F%89%E6%A0%91.md)
- [排序.md](https://github.com/IRVING-L/Algorithm_fromBilibili/blob/9b0fb6ad1fda9c51dbe7bd7dc420ef3755deed97/%E6%8E%92%E5%BA%8F.md)
- [档案与版本信息](../../sources/repos/repo-irving-l-algorithm-frombilibili.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
