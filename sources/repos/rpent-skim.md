# RPent · SKIM 公开代码核查

- **代码：** <https://github.com/RLinf/RPent/tree/dev/rpent-skim>
- **固定版本：** [e13e4b48baeb70b59252fe8cbcbf1590aadbec0d](https://github.com/RLinf/RPent/tree/e13e4b48baeb70b59252fe8cbcbf1590aadbec0d)
- **许可证：** [Apache-2.0](https://github.com/RLinf/RPent/blob/e13e4b48baeb70b59252fe8cbcbf1590aadbec0d/LICENSE)
- **论文：** [v2 原文](../papers/skim_2612_39037.md)
- **项目页：** [SKIM](../sites/rpent-skim.md)
- **核对日期：** 2027-01-02
- **复现边界：** 部分公开（选择器、HTTP/WebSocket 代理、配置、SAC 模块与单测公开；未发现该分支的作者训练策略权重、完整实验轨迹及所有论文设置的一键复现）

## 官方使用入口

[SKIM 用户指南](https://github.com/RLinf/RPent/blob/e13e4b48baeb70b59252fe8cbcbf1590aadbec0d/docs/source-en/rst_source/guides/skim.rst) 与 [资源页](https://github.com/RLinf/RPent/blob/e13e4b48baeb70b59252fe8cbcbf1590aadbec0d/docs/source-en/rst_source/resources/skim.rst) 已完整核对。安装 robot-libero 与 infra-skim 组件，配置 Codex 账户与 LIBERO-PRO 资源后用 rpent CLI：

```bash
./rpent-install.sh install robot-libero infra-skim --venv .venv-libero-skim
source .venv-libero-skim/bin/activate
rpent --robot libero --planner codex --libero-type pro \
  --model gpt-6-astra --reasoning-effort low \
  --suite libero_object_task --task 1 --seed 0 \
  --rho-image 0.1 --rho-action 0.1 --rho-text 0.1 --rho-memory 1
```

官方指南仅保证 tools + default context、关闭探索、使用 Codex 账户且 CODEX_API_KEY/CODEX_BASE_URL 未设置的运行组合；LIBERO、RoboCasa 支持固定与自适应阈值，Dual-Franka 和 YAM 仅固定阈值，AGIBOT G2 论文实验并未在该指南列作支持项。自适应配置由本地 policy_checkpoint 指向已有模型。论文和源码范围不可混同。

## 实际实现入口与边界

| 文件 | 核查结果 |
|---|---|
| rpent/planner/context/skim/runtime.py | SkimProcess 在会话内启动独立进程；预热 CPU encoder、创建 SkimSelectionStrategy 与 SkimProxy、写 ready URL，observe_result 记录下一轮 MCP evidence。 |
| proxy.py | HTTP 请求 decode → _select → strategy.compact_request → 紧凑 JSON → upstream，SSE 响应转发并记录 provider usage、延迟；支持 WebSocket。 |
| strategy.py | _pairs 关联原始 call/result，_snapshots 恢复最新物理状态；保护最近两个步骤、失败和特殊记录；_images、select_text、_actions、select_memory、apply_prefix 按阈值与保护约束重组。禁止 previous_response_id 形式，要求完整 input 历史。 |
| selection.py / features.py | 累积分数质量保留、同分偏好近期；64-bit dHash、CPU multilingual MiniLM encoder。CLI 阈值严格为 (0,1]，不支持论文形式化中的 0。 |
| rl/controller.py、policy.py、sac.py、reward.py | 阈值策略、特征、经验回放、SAC 和奖励实现均在。未做训练，与论文最终实验配置不必等同。 |
| components/infra/skim/component.toml | WebSocket、zstd、Codex、sentence-transformers、Pillow、uvicorn、starlette 等组件依赖。 |

核查了固定 Git tree 公开源码目录全部 24 个 Python 模块与 11 个单测文件，共 35 份 Python AST 解析成功；完整下载的 40 个文件与 Git tree blob SHA 一致。隔离直接执行原 selection.py 的 select_by_score_mass、_real 函数，9 项 CPU 断言通过（质量累计、同分新近优先、零分回退、阈值=1、不合法输入拒绝）。这不是整个 RPent 官方 pytest、LLM 调用、仿真或真机复现；未安装 GPU/模型/模拟器依赖。

## 对 wiki 的映射

- [SKIM](../../wiki/entities/paper-skim-context-management.md)
