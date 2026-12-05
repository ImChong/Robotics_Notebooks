## 摘要

<!-- 用一两句话说明本 PR 做什么、为什么需要。 -->

## 变更类型

<!-- 勾选适用项 -->

- [ ] 知识入库（ingest / wiki 内容）
- [ ] 维护脚本 / CI / 文档
- [ ] 前端（`docs/`）
- [ ] 其他：

## 验证

<!-- 列出你本地跑过的命令，例如： -->

- [ ] `make ci-preflight`（若改动 wiki/导出链）
- [ ] `make test` 或 `PYTHONPATH=scripts python3 -m pytest`
- [ ] 其他：

## 节点健康度（ingest / wiki 改动必填）

<!-- 粘贴 `python3 scripts/report_health.py --changed` 输出；ingest 还须使用显式路径实测全部直接关联 wiki 页（含未改动页），合并去重并标明未改动关联页；无关联页时说明。目标均为 3/3，低分须尽力修复，无法满分的行在缺项列写明具体原因及已尝试的修复。不得猜测分数；未验证页单列并说明原因。非 wiki 改动写「N/A」。Wiki Lint CI 实测比对变更页，未改动关联页仍须人工/agent 验收。规则见 schema/ingest-workflow.md 步骤 8.5 -->

## 相关 Issue

<!-- 如有，填写 `#123`；无则写「无」。 -->
