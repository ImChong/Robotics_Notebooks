# Stanford CS336 Lectures（讲义仓库）

> 来源归档（ingest）

- **仓库：** <https://github.com/stanford-cs336/lectures>
- **类型：** repo / course materials
- **对应课程：** [Stanford CS336 · Language Modeling from Scratch](../courses/stanford_cs336_language_modeling.md)
- **课程站：** <https://cs336.stanford.edu/>
- **课程站归档：** [sources/sites/stanford_cs336_language_modeling.md](../sites/stanford_cs336_language_modeling.md)
- **入库日期：** 2026-10-24
- **一句话说明：** Stanford CS336 Spring 2026 讲义仓库，包含 lecture_XX.py 可执行讲座和 lecture_XX.pdf 非可执行讲义。

## README 运行入口

README 描述的可执行讲座流程：

1. 使用 uv sync 安装 Python 环境，并克隆依赖 percyliang/edtrace。
2. 运行 python execute.py -m lecture_01 生成 var/traces/lecture_01.json。
3. 启动 edtrace/frontend 开发服务器，在浏览器中查看 trace；构建前端资源可用于部署到课程站。

仓库公开可读；GitHub 仓库元数据未返回许可证信息，因此不据此推断讲义或代码的授权条款。

## 参考入口

- [课程讲义仓库](https://github.com/stanford-cs336/lectures)
- [CS336 官方课程站](https://cs336.stanford.edu/)

## 2027-01-02 公开代码边界

核对讲义及五个作业仓库的 README、根目录、许可证文件、依赖文件与公开版本；作业适配器用于连接学生实现与测试，不能将空模板当成可运行完整模型。讲义 README 的编译命令引用 `execute.py`，当前讲义仓库根目录不含该文件，因此只保留官方说明，不宣称本地编译已跑通；在线交互 trace 是已有发布入口。检查了第一讲源码的 main、edtrace 导入和各作业适配器的接口/未实现占位；A3 没有 tests/adapters.py，README 提供学生 API 和自学运行入口。未执行作业训练。

| 仓库 | 核查 main commit | 根目录 LICENSE |
|---|---|---|
| [lectures](https://github.com/stanford-cs336/lectures) | [`de53a9f979a6`](https://github.com/stanford-cs336/lectures/tree/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e) | 未发现（不推断授权） |
| [assignment1-basics](https://github.com/stanford-cs336/assignment1-basics) | [`a158843b2010`](https://github.com/stanford-cs336/assignment1-basics/tree/a158843b20107949f1a8d7df1b05cd33b9166712) | MIT（文本） |
| [assignment2-systems](https://github.com/stanford-cs336/assignment2-systems) | [`ca8bc81a59b7`](https://github.com/stanford-cs336/assignment2-systems/tree/ca8bc81a59b70516f7ebb2da4808daade877c736) | MIT（文本） |
| [assignment3-scaling](https://github.com/stanford-cs336/assignment3-scaling) | [`03e9372992e9`](https://github.com/stanford-cs336/assignment3-scaling/tree/03e9372992e913061b9e78b5cfcb62ad8a87de35) | MIT（文本） |
| [assignment4-data](https://github.com/stanford-cs336/assignment4-data) | [`0555bea66369`](https://github.com/stanford-cs336/assignment4-data/tree/0555bea66369872d912652debf10b115ca0688c8) | MIT（文本） |
| [assignment5-alignment](https://github.com/stanford-cs336/assignment5-alignment) | [`c2734a263087`](https://github.com/stanford-cs336/assignment5-alignment/tree/c2734a26308710949fe13226960a1e8cece94b7e) | 未发现（不推断授权） |

详见 [五项作业与课件索引](../courses/stanford_cs336_language_modeling.md)。
- **核对范围：** 上述六仓库 README 全文、根目录及关键测试接口，非全部代码审计。
- **通读：** 已完成
