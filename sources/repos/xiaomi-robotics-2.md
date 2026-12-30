# XiaomiRobotics/Xiaomi-Robotics-2 官方仓库

- **类型：** repo（发布占位）
- **机构：** 小米机器人实验室（Xiaomi Robotics）
- **链接：** <https://github.com/XiaomiRobotics/Xiaomi-Robotics-2>
- **项目页：** <https://robotics.xiaomi.com/xiaomi-robotics-2.html>（[归档](../sites/xiaomi-robotics-2.md)）
- **版本：** [32755558d700f6b695d2a987e9ab05cd826faaa2](https://github.com/XiaomiRobotics/Xiaomi-Robotics-2/tree/32755558d700f6b695d2a987e9ab05cd826faaa2)
- **核对范围：** 2026-12-30 GitHub API 递归树与 README 全文；树仅 LICENSE（Apache-2.0）、README.md，README 明确后续才开放模型及 API；HF 官方组织 API 按 XR-2 模型名检索为空。许可仅适用于已发布仓内文件，未发布权重许可未知。
- **通读：** 已完成
- **沉淀到 wiki：** [Xiaomi-Robotics-2](../../wiki/entities/xiaomi-robotics-2.md)

## 开放边界

无训练、评测、仿真、部署脚本或可执行入口，无权重。仓库不支持复现原始成果。官方 README 记录 >200 成功展示、6 项微调效率、工厂 3294 箱与家务 >25 分钟，实际评测口径见官方技术博客。源码运行时序图不适用。

## 复现准备

待开放后检查动作坐标和单位、状态动作对时、历史 buffer 与 KV cache 版本契约、执行反馈回填、推理尾时延与安全重置，再以有时间戳的真实轨迹评价性能；目前没有执行任何 XR-2 模型。
