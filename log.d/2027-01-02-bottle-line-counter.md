## [2027-01-02] ingest | 收录 Bottle Line Counter 的 4,422 B CNN 与整数规则计数

- 原仓库固定 4781743f，核查真实模型尺寸与 codec、1,664 计时记录，区分同一录像与跨产线验证、虚拟计时与实机、参数与 flash/RAM。
- 核查原 C 行为测试 9/9、非 MOT 检测/事件重算；TrackEval 缺失导致原完整 accuracy.json 对照未通过。
- 新增项目实体及原始仓库归档，接入目标检测与模型架构 Stage 5。
