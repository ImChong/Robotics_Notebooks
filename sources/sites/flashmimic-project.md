# FlashMimic 项目页与模型权重

- **链接：** <https://flashmimic.github.io/>
- **论文：** <https://arxiv.org/abs/2612.45543v1>
- **代码：** <https://github.com/caozx1110/FlashMimic>
- **权重：** <https://huggingface.co/caozx1110/FlashMimic>，HF revision 3da313db0cf777fbff5eeea59fbd93b48788b9d6
- **核对范围：** 2026-12-31 HTTP 200 HTML，官方渲染数据 data.js（schema flashmimic-ghpages-20261229-final）的论文/作者、表格、真机与极速预设字段；公开 HF 完整模型卡、文件清单、export_report.json、sim2sim_summary.json 和两个 YAML。未逐个观看视频、未下载全数据。
- **通读：** 已完成

官网新增极速预设与论文 Table 1 默认设置分开。H200 15m fast n=3 99.95% Uni/94.22% Strict、9.16mm L、70.4mm drift、124.6GiB 峰值；4090 10m fast n=2 99.77%/88.50%、11.88mm、105.4mm、18.7GiB。官方项目/README 的 C6 “60 ms”与论文 Table 9 20ms 有冲突，不能当作同口径。
HF 公布仅 1.5h H200 seed42 默认仿真 EMA，不是 Real：129419/129430 Uni（99.992%）、123219/129430 Strict（95.201%），8.38mm/57.2mm；论文 n=3 平均不同。API 总存储97,735,741 bytes，Apache-2.0；其他 robust 权重 staged，Real/T800/Terrain 未确认发布。默认部署 YAML 明确关闭 joint clamp/torque guard，不适合直接真机。报告 128 合成样本 ONNX/PyTorch 互验，CPU Sim2Sim 8/8 含 orientation-only 配置，不代替实机安全验收。本次独立下载两 ONNX 与两 YAML，4/4 SHA256 与官方 manifest 匹配；CPU ONNX 8 个合成输入，actor 与含 decoder 模型 actions 差0，输出有限，非动作跟踪复现。

## 2027-01-02 复查

项目页 HTML 与 data.js 可访问（schema 不变），页面仍保留既有论文评测；新 45 分钟配方来自 [官方仓库固定提交](https://github.com/caozx1110/FlashMimic/tree/c63c3c1f2b254f60522e3f12a913d4db226c3cdb/README.md)，不可与论文旧版本拼接为同一组实验。Hugging Face API 当前 revision 仍为 3da313db0cf777fbff5eeea59fbd93b48788b9d6，12 个文件（含默认 actor、两 ONNX、两 YAML、报告和 manifest）；未发现新快速配方独立检查点。本次未重新下载权重。

- [源码归档](../repos/flashmimic.md)
- [wiki 实体](../../wiki/entities/paper-flashmimic.md)
