# EgoProbe 官方评测仓库与数据

- **类型：** repo
- **原始仓库：** https://github.com/hkkkpang/EgoProbe
- **固定代码：** https://github.com/hkkkpang/EgoProbe/tree/3a5a197f8ba22cd3582e5aecf25c2a1b35f74b34
- **许可：** MIT（代码）
- **数据：** https://huggingface.co/datasets/hkkkpang/EgoProbe/tree/a002155d29ce293ccb1b82f42aea39ce1e78b6c1
- **核对日期：** 2026-12-26
- **映射：** [EgoProbe](../../wiki/entities/paper-egoprobe.md)

## 源码核验

实际阅读 README、LICENSE、data/README、evaluation/run_eval.py、core/runner.py、data/tasks.py、data/package.py、core/remote_eval/runner.py、score_results.py、adapters/README 和 streamforest/adapter.py 的核心流程。run_eval --dry-run仅检查任务选择和媒体存在性，不等于解码。prepare_tasks仅将问题/选项与合法媒体时间范围交给 adapter，不给评分标注。execute_stream 按 query_time/sample_id 排序；单帧前瞻留在runner，不能越过query交给adapter；固定chunk持久写入，未满块仅在 answer_context 隔离分支中临时observe。隔离恢复失败停止该流。API sampled prefix单独记录，不等同流式；远端调用收费、源视频隐私需独立授权，本次未发API。_score_multi 检查合法Yes才执行R2，拒绝重复turn、不合法option和冻结选择外sample；条件准确率与全体joint分母并列。

HF 数据公开非 gated，README/SCHEMA 与三份 actual JSON 已取得，使用固定代码 `load_package` 实际运行，3595 tasks/671 streams/1137 base single/1229 echo single/1229 echo multi。670 QaEgo4D 视频流、1 EgoLife participant stream。QaEgo4D 905 Base/1198 Echo ST/1198 MT；EgoLife 232/31/31。独立断言1229对父子 query time、stream、R2选项、答案一致；R1均 o0 Yes。SHA256:
- annotations.json 75f14f49922d3e7a9268570c7b2637b667704db32853e3301c9c4449605322d5
- questions.json 032e6bcd4926de3c11b9dfa245ca9f8a55523d8d6f04d605262aaac4efe38b41
- streams.json 2dadb1d60cb37eec4c30284b4d2c708ac4444914ae175ff16335f75fdf6e93aa

公开 package 无500负R1；模型权重、原始视频、Ego4D授权、EgoLife A1_JAKE DAY1–7媒体需自行准备。数据card未声明标准许可，须遵循原视频及标注条款。媒体实际大小校验和ffprobe index见data/README；重叠处理有固定配置。未执行推理、视频解码或所有17种模型；指南列出5流式、4离线、2 API。
