# Google OR-Tools（Google Optimization Tools）

- **地址：** https://github.com/google/or-tools
- **官网：** https://developers.google.com/optimization/
- **发布：** [v10.0-rc.1](https://github.com/google/or-tools/releases/tag/v10.0-rc.1)，2026-11-23，预发布；固定提交 ffea732ce3b6f928e117914521b1f4be67ebcad9。
- **许可证：** Apache-2.0（固定 tag 的 LICENSE）；外部求解器各依赖其许可，Gurobi 等不因接口免费而免许可。
- **核对范围：** 2026-12-28 通过 Git 获取固定 tag，通读 README、LICENSE 标题、routing/docs/migration.md 和官方 release 技术变更（平台、依赖、API、Routing、CP、CP-SAT、FlatZinc、MathOpt、LP、Graph 等）；阅读 CP-SAT simple_sat_program、MathOpt basic_example、Routing vrp、vrp_pickup_delivery、vrp_time_windows 官方示例控制路径。核查官网 CP-SAT、Routing、MathOpt 技术指南。未逐行审计全套 C++ 实现。
- **通读：** 已完成
- **开放范围：** C++ 引擎、Python/Java/C# 封装、文档、测试与样例；分别使用 CMake/Bazel。PyPI 普通版本为 9.15.6755，--pre 可发现 10.0.0rc1；RC wheel 实装验证成功，import ortools 的 __version__ 返回 10.0.0，发行元数据仍为 10.0.0rc1，不是稳定 GA。

## RC 重点（以 release 和实际 tag 为准）

- C++20、Python >=3.10、JDK21、CMake>=3.25，.NET8 默认；Python 3.15 增加 wheel，free-threaded 构建目标尚无公开 wheel；Python 各 wrapper 全面使用 pybind11，Java/C# 仍使用 SWIG。Protobuf Python 7.35.x。README Codemap 和旧 Make 段有历史残留，新版以 release 为准。
- Routing 从 constraint_solver 独立为 routing 模块，C++ namespace operations_research::routing；Python 旧 pywrapcp 删除，新分为 ortools.routing.python.routing 与 ortools.constraint_solver.python.constraint_solver。API 改 snake_case，类名仍 CamelCase；Java/C# 也改命名空间。pywraplp 新路径 ortools.linear_solver.python.pywraplp。
- Routing 启用 ILS 的方式从布尔选项改为填充 iterated_local_search_parameters；增加多种接受策略、变量 transit、广义 disjunction 与 PathState 解耦；CP-SAT 增加调度局部搜索和多个 probing 子求解器；MathOpt 增加 HiGHS callback 等，删除部分废弃输出字段；C++ 拆分共享库。新版本是破坏性升级，不可凭发布说明推断所有业务模型更快。

## 源码与实测

实际使用 Python3.12，CPython manylinux x86_64 的 OR-Tools 10.0.0rc1 wheel，Protobuf7.35.1（与 9.15.6755 版本分离的 RC Python 路径；依赖分别安装，未修改系统）。运行 tag 样例：

| 样例 | 运行结果 |
|---|---|
| ortools/sat/samples/simple_sat_program.py | x=1,y=0,z=0，满足 x!=y |
| ortools/math_opt/samples/python/basic_example.py | GSCIP 目标2.5、x=1 |
| ortools/routing/samples/vrp.py | ROUTING_SUCCESS，目标/总长4384m，只有车辆3使用；不是最优性证明 |
| ortools/routing/samples/vrp_pickup_delivery.py | 总长6916m，含成对取送、同车、距离顺序及全局 span 代价 |
| ortools/routing/samples/vrp_time_windows.py | 总时间82min，含等待与到达时间范围 |
| 本地构造三任务调度 | CP-SAT OPTIMAL makespan7，开始0,3,3；A/B共工位时长3/4，C时长2须等A完成 |
| 本地构造连续 LP | GLOP、PDLP、HiGHS 均报告 OPTIMAL，目标10（PDLP 9.999999999999767） |

以上仅小样例和功能验证，非吞吐/机器人实机/大规模求解性能 benchmark。

## 关联
- [官方文档归档](../sites/ortools.md)
- [OR-Tools 实体](../../wiki/entities/project-ortools.md)
