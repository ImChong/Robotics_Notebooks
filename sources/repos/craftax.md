# MichaelTMatthews/Craftax

> 来源归档（repo）

- **代码：** <https://github.com/MichaelTMatthews/Craftax>
- **核对快照：** [`d8499d3`](https://github.com/MichaelTMatthews/Craftax/tree/d8499d3c3750ee1ec403871080a957fd8d7d633d)
- **开放状态：** 已开源纯 JAX/XLA 实现的 Craftax 与 Craftax-Classic 基准环境（兼容 Gymnax 与 JaxUED 接口）。
- **核对范围：** `README.md`、`craftax/craftax_env.py`、`craftax/craftax/envs/craftax_symbolic_env.py`、`craftax/craftax/game_logic.py`。
- **通读：** 已完成

## 核心入口与模块

- 环境工厂：`craftax/craftax_env.py:make_craftax_env_from_name(name, auto_reset)` 分发 `CraftaxSymbolicEnv` / `CraftaxPixelsEnv` / `CraftaxClassic*Env`（及其 `NoAutoReset` 乐观重置变体）。
- 函数式转移循环：`CraftaxSymbolicEnv.reset_env()` 调用 `generate_world()` 初始化 9 层地下城状态，每步 `step_env()` 调用 `craftax_step()`、`is_terminal()`、`log_achievements_to_info()` 与 `render_craftax_symbolic()`，全程支持 `jax.vmap` / `jax.jit` GPU 编译执行。

## 对 wiki 的映射

- [`wiki/entities/paper-rcl-ref-3145193f87c43012f17a-craftax-a-lightning-fast-benchmark-for-open-ende.md`](../../wiki/entities/paper-rcl-ref-3145193f87c43012f17a-craftax-a-lightning-fast-benchmark-for-open-ende.md)
