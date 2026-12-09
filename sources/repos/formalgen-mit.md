# lamm-mit/FormalGen｜官方代码

- **仓库：** <https://github.com/lamm-mit/FormalGen>
- **核对快照：** [84c9d2a565a9c4be022d13d3ca33522b044030e4](https://github.com/lamm-mit/FormalGen/tree/84c9d2a565a9c4be022d13d3ca33522b044030e4)
- **许可：** Apache-2.0
- **核对范围：** README、验证文档、保存案例入口 `scripts/run_example.py`、`library.read_case/verify_case`、`verification.verify/audit_certificate` 及模型生成与测试说明；仅静态读码、核对文件与清单，未运行 Lean、在线模型或 CalculiX。
- **通读：** 已完成

`Composition.ipynb` → `Discovery.ipynb` → `Test.ipynb` 是公开案例；已归档案例可不使用 API key，归档回归不等于实时有限元重跑。自选 PDF 的完整流程需要模型 API、Lean 4.12.0 + mathlib、Poppler 与匹配的模拟器。仓库有检索式和文献清单，不等于再发布两套全部文献 PDF。作者提醒在线流程会执行模型生成的测试脚本；使用独立受限环境，只给文件、计算与网络所需权限。
