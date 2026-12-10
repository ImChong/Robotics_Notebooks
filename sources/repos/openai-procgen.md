# openai/procgen

> 来源归档（repo）

- **代码：** <https://github.com/openai/procgen>
- **核对快照：** [`37b521d`](https://github.com/openai/procgen/tree/37b521d8b6f8aa345fd9d3d74ca9eb8a71df80ef)
- **开放状态：** 已开源 C++ Qt 程序化游戏引擎、libenv 向量环境接口以及 `gym3` / OpenAI Gym 注册封装。
- **核对范围：** `README.md`、`procgen/env.py`、`procgen/gym_registration.py`。
- **通读：** 已完成

## 核心入口与模块

- 环境构造入口：`procgen/gym_registration.py:make_env` 或直接使用 `procgen/env.py:ProcgenEnv`（基于 `gym3.libenv.CEnv`）；初始化时通过 `builder.build()` 加载预编译 C++ 共享库并将 `num_levels`、`start_level`、`distribution_mode` 传入 `libenv` 参数，在 C++ 端按种子实时生成关卡并返回统一 `64×64×3` RGB 与 15 维离散动作步进接口。

## 对 wiki 的映射

- [`wiki/entities/paper-rcl-ref-5c37def65669693c1520-leveraging-procedural-generation-to-benchmark-re.md`](../../wiki/entities/paper-rcl-ref-5c37def65669693c1520-leveraging-procedural-generation-to-benchmark-re.md)
