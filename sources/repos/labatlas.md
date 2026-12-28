# LabAtlas 官方代码

- **地址：** https://github.com/CSU-JPG/LabAtlas
- **固定提交：** 18bf059d4edd5a1cf1ab28050ed727d0aee459bd（2026-12-25）
- **许可：** Apache-2.0，第三方资产与 NVIDIA 容器分别遵守相应协议。
- **论文：** https://arxiv.org/abs/2612.35038
- **项目页：** https://csu-jpg.github.io/LabAtlas.github.io/
- **数据：** https://huggingface.co/datasets/CSU-JPG/LabAtlas
- **核对范围：** 2026-12-28 read Git 索引、README、pyproject、docs/setup、simbench/client.py、runtime/server.py/core.py 的接口和关键入口、Harbor entry、003_lever_balance 独立 verify.py；核对45任务目录、配置、容器/数据依赖。未运行 Isaac Sim、GPU/模型评测或外部凭证调用。
- **运行结构：** `labatlas` CLI 指向 `simbench.harbor.__main__:main`；`simbench/harbor/entry.py` 包装 Harbor，`RobotClient` 提交 HTTP JSON 及接收图像 wire 数据；`runtime/server.py` 分发至 `Trial`（`core.py`）验证动作范围、时钟和额度，并请求工作站。Verifier 在独立目录验证最终可信结果，`verify.py` 输出 reward.json、reward.txt 与 scoring_evidence.json；缺失/无效证据记录为 infrastructure_error.json，而非伪造0分。
- **复现入口：** Python 3.12、Harbor 0.23.0、Docker NVIDIA Isaac Sim 6.2.0，获取场景与参考动作另行 staging（`scripts/prepare_assets.py`）；`labatlas check -t all -a oracle`、`labatlas run -t 003 -a oracle`。标准 agent 评测需要对应官方模型访问。无特权 full-state 模式当前未实现。真实 GPU 仿真与 agent 封装测试不等于真机实验。

- **实际 CPU 校验：** 原仓库运行 `python -B -m unittest discover -s tests -p 'test_*.py'`：93 tests、88通过、5跳过（未安装 pinned Harbor 环境）。输出中的 synthetic camera failure 为测试预设情景。覆盖模拟 RPC、预算、相机、verifier/数据 staging 等单元和测试替身，不是 GPU/full-stack Oracle 或模型评测。
- **关联：** [论文](../papers/labatlas_arxiv_2612_35038.md) · [站点](../sites/labatlas.md) · [数据](../datasets/labatlas.md) · [实体](../../wiki/entities/paper-labatlas.md)
