# BinEgo-360 Workshop & Challenge：一手材料核查

- **原文：** [ICCV 2025 工作坊组织者完整页面](https://x360dataset.github.io/BinEgo-360/)
- **核对范围：** 通读挑战赛官网的节目、数据卡、两条赛道、公开基线、获奖名单、提交规则、伦理及引用段；另静态追读官方链接的开发工具包 TAL 评测入口。
- **通读：** 已完成
- **对象身份：** 官方页为工作坊和挑战赛主文档，不是完整论文的替代品。官方引用的 [360+x 原论文](https://openaccess.thecvf.com/content/CVPR2024/html/Chen_360x_A_Panoptic_Multi-modal_Scene_Understanding_Dataset_CVPR_2024_paper.html) 是数据底座；个别获奖报告和邀请讲座另属其他作品。
- **核对重点：** 赛道各自的指标、验证与隐藏测试分离、数据许可的使用限制；开发工具包评测输出不等于竞赛官方得分。
- **源码固定版本：** [x360dataset/x360dataset-kit @ 7c40ba7](https://github.com/x360dataset/x360dataset-kit/tree/7c40ba7acd8db66d57f293458421c01fd12a3efa)。入口 `run/TemporalAction/eval.py` 读取模态开关与配置、构建 test loader，加载 EMA，然后调用 `valid_one_epoch`；用本地 `ANETdetection` 或只写结果，未执行代码。
