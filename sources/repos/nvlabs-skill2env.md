# NVlabs/Skill2Env 官方仓库

- **源码：** [NVlabs/Skill2Env](https://github.com/NVlabs/Skill2Env)
- **固定版本：** [8cef4aeeb1e859a9ea9b8963e13af981672724fe](https://github.com/NVlabs/Skill2Env/tree/8cef4aeeb1e859a9ea9b8963e13af981672724fe)，包版本 0.3.0。
- **论文：** [arXiv:2612.31936v1](https://arxiv.org/abs/2612.31936v1) · [论文归档](../papers/skill2env-arxiv-2612-31936.md)。
- **开放范围：** 任务合成器、SkillHub、Harbor 数据集公开；项目自有代码 Apache-2.0，第三方 Skills 各自许可；[SkillHub/README](https://github.com/NVlabs/Skill2Env/blob/8cef4aeeb1e859a9ea9b8963e13af981672724fe/SkillHub/README.md) 与许可 CSV、原许可文件。当前树计数为 2,396 个 SkillHub/skills 下的 SKILL.md。未见论文完整训练脚本、S2EBench 本地任务包、RL checkpoint；论文另链 [参考训练库 Linex](https://github.com/billxbf/Linex)，不能等同训练资产已齐备。
- **核对范围：** README、pyproject.toml、THIRD_PARTY_NOTICES.md、LICENSE、SkillHub README 和文件树；读取 cli、batch、pipeline、generator、axes、validation、buildaudit、task_config、output 核心实现；2026-12-31。
- **通读：** 已完成

## 实际运行入口

`pyproject.toml` 将 `skill2env` 指向 `skill2env.cli:main`，Python ≥3.12，Harbor==0.16.0，PyYAML/rich。生成需要 Linux Docker 服务、uv、Codex CLI 已授权凭据及生成阶段网络。作者 quick start 用 game-developer 示例、2 个任务与 2 workers，4 CPU 约 20–30 分钟是 README 估计；不是本机实测。禁止把个人授权文件放入任务产物。

```bash
uv sync
uv run skill2env generate --input-root SkillHub/test_samples/game-developer --out output/quickstart --max-tasks-per-skill 2 --max-parallel-workers 2
```

- `cli._run_generate` 先 discover_skills、创建 RunTracker、prepare 生成镜像，再启动 BatchRunner；每项 SkillPipeline.load bundle、analyze workflow、sample_axes、create variant。Planner 失败时退化为一个任务候选；不保证一定成功。
- `generator.ContainerizedCodexRunner` 包装 Codex 容器，默认 gpt-5.6-sol、xhigh、CLI 0.146.0，最高 8 workflows、默认 4 并发 workers、任务上限 128 MiB、creator timeout 3600 s。
- `pipeline._run_variant` 宿主写权威 task.toml，检查体积，`TaskPostChecker.check` 核验目录、symlink、Bash 语法、privileged COPY/ADD 与凭据/私有来源泄漏；`BuildAuditor.audit` 判断 registry，解析/固定 digest，调用 `HarborTrialRunner.run` 各自 fresh trial Oracle/NOP。源码 `reward_passes` 要求所有数值叶等于 1（浮点容差），NOP 默认要求数值均值≤0；在规定 [0,1] 域内意味着全部 0，不推广到任意有符号奖励。
- `output.publish_task` 仅发布通过本地验收的候选到 output，`write_corpus_manifest` 记录 provenance；CLI 另有 submit 发布 Harbor Hub，默认不公开，本次没有使用。
- 局部验证：16 个 Python 模块 AST 解析全部通过；从 validation.py 提取原有三项纯函数 `reward_passes`、`reward_mean`、`_numeric_leaves` 在隔离命名空间运行 8 项断言（满分/部分分/多指标/NOP 均值/空奖励等）全部通过。没有 Docker、Codex 授权或 GPU rollout，未运行完整任务生成、镜像 trial、训练或评测；仓库未见上游独立 tests 目录。

## 关联

- [Harbor 数据版本](../datasets/skill2env-harbor.md)
- [Skill2Env 知识页](../../wiki/entities/paper-skill2env.md)
