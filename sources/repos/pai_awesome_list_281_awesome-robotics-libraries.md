# Awesome Robotics Libraries

- **类型：** 机器人软件库策展目录与生成工具
- **上游仓库：** https://github.com/jslee02/awesome-robotics-libraries
- **版本：** [`98c7b979`（2026-10-26）](https://github.com/jslee02/awesome-robotics-libraries/tree/98c7b979a2bab7363a0444d1ecfecfbe45ba3c5a)
- **核对日期：** 2026-12-01
- **核对范围：** 通读固定提交的 README（含折叠区）、CONTRIBUTING 与 COMPARISONS；核对 16 个分类数据、条目 JSON Schema、校验与生成入口及其工作流。未逐个安装或审计目录指向的第三方软件。
- **通读：** 已完成
- **开放状态：** 仓库包含目录数据、生成与校验脚本及测试，根许可为 CC0-1.0；被收录软件各自授权，含商业产品。该仓不是统一软件包，也不分发所有下游实现。
- **历史来源：** 2026-09-20 从 natnew 的 Related Awesome Lists（281/384）首次入库；本次补一手核对，沿用 [现有实体](../../wiki/entities/painode-281-awesomeroboticslibraries.md)。

## 一手材料

- [目录与分类](https://github.com/jslee02/awesome-robotics-libraries/blob/98c7b979a2bab7363a0444d1ecfecfbe45ba3c5a/README.md)：共 16 类，YAML 源数据共 228 条，计入折叠条目和 related lists，不等同于 228 个活跃开源库。星标与活跃标签的快照基准为 2026-10-12。
- [维护及准入](https://github.com/jslee02/awesome-robotics-libraries/blob/98c7b979a2bab7363a0444d1ecfecfbe45ba3c5a/CONTRIBUTING.md)：按软件主要职责非机器人类型分类；GitHub 项目标准通道看仓龄、星标、外部报告人数、活动和许可，另有快速通道及维护者例外。准入与排序都不是性能认证。
- [选型对照](https://github.com/jslee02/awesome-robotics-libraries/blob/98c7b979a2bab7363a0444d1ecfecfbe45ba3c5a/COMPARISONS.md)：页面标注 2026 年 2 月。接触求解、可微性与 GPU 能力可能只覆盖特定后端；不将此表当成最新版本保证或单一统一基准。

## 可运行的目录生成链

`data/*.yaml` 是编辑源，`data/as-of.txt` 固定元数据日期。独立的 `scripts/validate_entries.py` 按登记分类和 `schema/entry.schema.json` 检查；`scripts/generate_readme.py` 读取分类与固定日期、折叠归档或超过失活阈值的条目后生成 README。两者由命令和 CI 分别调用，生成器不调用校验器。

在该固定版本实跑验证：228 条校验通过、重新生成 README 无 diff、`python3 -m unittest discover tests` 的 10 个用例通过。未执行在线元数据刷新或外部全量链检。

## 对 wiki 的映射

- [现有机器人软件库目录实体](../../wiki/entities/painode-281-awesomeroboticslibraries.md)
- 初次发现链：[Physical AI 并集目录](awesome-physical-ai-union-catalog.md)
