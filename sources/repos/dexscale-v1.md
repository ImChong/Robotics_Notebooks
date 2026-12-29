# NVlabs/DexScale 1.0.0 官方发布归档

- **链接：** <https://github.com/NVlabs/DexScale>
- **版本：** release/1.0.0，`333a34ff0a60efd3ba37654d364e2381f994e14f`。
- **核对范围：** 官方 README、[核心手册](https://github.com/NVlabs/DexScale/blob/333a34ff0a60efd3ba37654d364e2381f994e14f/docs/concepts/architecture.md)、[运行入口](https://github.com/NVlabs/DexScale/blob/333a34ff0a60efd3ba37654d364e2381f994e14f/src/dex_scale/runners/rollout.py)与发布许可证；未执行训练、仿真或真机。
- **通读：** 已完成
- **许可：** [NVIDIA License](https://github.com/NVlabs/DexScale/blob/333a34ff0a60efd3ba37654d364e2381f994e14f/LICENSE) §3.3 将使用限于 NVIDIA 处理器上的非商业研究或评估，不能按 Apache/MIT 式开源理解。

把仿真采集、节点本地 GPU replay 和学习器拆成可分别管理的进程。

学习器消费本节点经验、更新后发布策略；跨节点同步梯度而不是 replay 载荷。

部分配置在更新边界生效；替换采集器后旧奖励轨迹仍可能留在缓存；在线改参不等于弹性扩缩容。

## Release 1.1.0 补充（2026-12-29）

- **发布提交：** [bc8a6354251dc6b0c7f217c08277862394fde756](https://github.com/NVlabs/DexScale/commit/bc8a6354251dc6b0c7f217c08277862394fde756)，官方 README 与提交 diff 核对。
- **版本边界：** Lab v3.1.0 (ea68a5be7af4e4bc6d8f9d8d24f51c2a189af278)、Isaac Sim 6.3.0.0、DexRL/DexScale 1.1.0；可选 Dex/Fabrics 1.1.0。固定版本及容器 digest；stage-reuse patch 需匹配 Lab 版本。安装先 sync 模拟器锁定依赖，安装应用后不要再次 uv run/sync。
- **复查重点：** Rerun lifecycle 不再拦截 SDK server startup/disconnect，Isaac Lab 管理 loopback server；保持跨 play recording ID、禁用 recorder live plots，worker pool 清理已退出 worker 的进程组子进程。测试新增真实子进程 fixture（本次仅静态核对未运行），以及 Newton graph capture 更新后的探针。默认 Ant 20 updates 是安装验收，不是收敛训练。
- **论文版本：** arXiv 2612.04162v2 未变化；不把发布工程更新作为作者论文性能结果的新验证。未运行 GPU/OSMO/Rerun。官方 [文档](https://nvlabs.github.io/DexScale/) 和 [源码](https://github.com/NVlabs/DexScale/tree/bc8a6354251dc6b0c7f217c08277862394fde756)。
