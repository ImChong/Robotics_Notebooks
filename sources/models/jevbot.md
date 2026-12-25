# JevBot 官方适配器权重

- **模型：** <https://huggingface.co/AIGeeksGroup/JevBot>
- **固定修订：** <https://huggingface.co/AIGeeksGroup/JevBot/tree/543d375b2df3a27ecf4b7ccd2f4309290ca4155e>
- **基座：** <https://huggingface.co/Maincode/Matilda-Decision-v1>（源码 setup 固定 be4954283ee026a279b01ffe21b7579b10d4465d）
- **核对范围：** 模型卡、HF API 公共非 gated 元数据和文件清单、最终 train_state.json 和 adapter_config.json；未下载 safetensors 或核验权重数值。
- **通读：** 已完成

最终 keyframe 模型适配器的顺序：bc/1_500demos → bc/2_1000demos → bc/3_1000demos_more_epochs → rl/1_20updates → rl/2_40updates。每阶段各有 adapter、readout、kf_head、train_state；最终读取最后一段头。最终 train_state 确认 kf_bins=[200,144]、flat head、init_policy=rl/1_20updates、20次当前阶段更新，adapter 配置 r=32、alpha=64 且匹配排除 visual 的投影层。DAgger 两阶段没有关键帧头，是45步进选项消融。公开目录未见单独 RM75 适配权重；模型卡未声明独立许可，不推定商用。

- [JevBot](../../wiki/entities/paper-jevbot.md)
