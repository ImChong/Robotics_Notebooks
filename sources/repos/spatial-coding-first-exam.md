# Spatial Coding First Exam 开源评测与原始结果

- **类型：** repo
- **仓库：** <https://github.com/GANWANSHUI/Spatial-Coding-First-Exam>
- **固定版本：** [7d4c036a220c680208ce61a60c05c919e4d5f545](https://github.com/GANWANSHUI/Spatial-Coding-First-Exam/tree/7d4c036a220c680208ce61a60c05c919e4d5f545)
- **许可证：** 代码 Apache-2.0，数据以及样本独立条款，ScanNet/ScanNet++同意条款/签署后才可分发；不能把Google Drive可见链接当全数据无条件授权。
- **核验日期：** 2026-12-26
- **通读：** 已完成
- **核对范围：** README、Datasets、Reproduction、核心overall.py/metrics/geometry/bridge/cameras/generate/local_sandbox/benchmark/score，以及完整reference summary、per-case CSV与frozen index；未遍历所有CLI/测试文件、未取得完整受限数据集、未运行API或Blender场景渲染（本地4.3.2而官方4.5.3）。
- **对应详情：** [Spatial Coding First Exam](../../wiki/entities/paper-spatial-coding-first-exam.md)

## 真实可复现路径

- `data/index.jsonl`120 target，每个5视图，6数据集各20；四输入profile single_rgb/single_calibrated/mv3_narrow/mv3_wide。数据包官方Google Drive 307MiB，不随repo全部开放；已附GraspNet和nuScenes两个有评测参考样本，ScanNet++仅程序（授权后取原图与标注）。三场景×四profile共12保存程序。官方默认tabletop replay成绩AbsRel1.0874、mIoU.6681、SSIM.5399不等于GPT-6.3总体成绩。
- `tools/overall.py`纯标准库读取6个20 case的full summary，拒绝不完整/错误profile/缺项，实际运行输出75.07/71.29/84.45/80.67/81.11/84.46和79.51/100。完整120 CSV行与index scene ID、6组计数逐项对应；从CSV独立计算AbsRel .0824343、δ1 .9295035、point_m 1.1551604、cd_m .3733908、coverage_3d .9994137，mIoU不能代用逐场均值。九核心Python及三数据文件固定blob sha全部吻合并AST检查；原 numpy 函数合成CPU断言（缺失深度计错、未知语义FN、ray length到z等）及120行/目标匹配共9项通过，非重新渲染120真实预测。
- 公开 `scfe.generate` 接收HTTP或Codex，默认无限轮模型停止，但3次连续无效默认中止；本地每轮在隔离Blender只读取任务相关文件，提示不读GT，不调用辅助感知；保留最后有效build。与论文shell工具模式不同，发布HTTP/Codex transport生成JSON代码、给回预览，不声称当年所有运行完全同一harness。API retries仅明确瞬时状态，未记录请求内容/图片/凭证；不实际发请求。
- Bridge检查可见mesh语义id或parent，使用估算K或给定K，OpenCV→Blender坐标变换、Cycles CPU 8samples 2线程、约640宽预览、输出scene.blend/cameras.json/build_complete.json及哈希。评测分开，摄像机估计映射到depth grid而不是借用GT内参预测；旧legacy_gt策略仅另行标记，不混无标定成绩。`surface_metrics`没有估计K或共同有效像素时返回None及coverage。
- 新生成代码隔离实现支持bubblewrap与局部Linux chroot/seccomp、非特权UID、资源限制和无网络；项目安全机制不是执行任意不可信代码的无漏洞保证。未运行模型生成的任意代码，未提交数据或访问账户，未验证全量chroot集成。
