# WorldAAKit 源码与评测证据

- **官方仓库：** [固定提交 155be39b](https://github.com/MassLab-SII/WorldAAKit/tree/155be39b3bcbe34fdb615cbc89badd05f8723a96)。
- **版本及许可：** [pyproject.toml](https://github.com/MassLab-SII/WorldAAKit/blob/155be39b3bcbe34fdb615cbc89badd05f8723a96/pyproject.toml)声明 0.1.0、Python ≥3.10，不当作正式发布标签；自产源码 Apache-2.0，第三方见 [THIRD-PARTY-NOTICES.md](https://github.com/MassLab-SII/WorldAAKit/blob/155be39b3bcbe34fdb615cbc89badd05f8723a96/THIRD-PARTY-NOTICES.md)。
- **核对范围：** README、构建与许可、执行入口与规划、阶段存储和评分。未运行自检、模型或仿真。
- **通读：** 已完成
- **入口：** [cli.py](https://github.com/MassLab-SII/WorldAAKit/blob/155be39b3bcbe34fdb615cbc89badd05f8723a96/src/worldaakit/cli.py#L264-L405) 的 main 调用 EvaluationRunner；[runner.py](https://github.com/MassLab-SII/WorldAAKit/blob/155be39b3bcbe34fdb615cbc89badd05f8723a96/src/worldaakit/runner.py#L404-L695) 区分 predict 和 rollout，用 ExecutionEngine 执行，再写案例、预测和评分。score-from 不构建模型实例。
- **更新：** [Muse Video Physics-IQ Verified 支持](https://github.com/MassLab-SII/WorldAAKit/commit/3228f74f771b33d4cd4e3570230062d02e77de30)已进入该快照；代码更新不等于论文榜单已重算。
