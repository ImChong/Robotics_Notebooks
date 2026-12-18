# Freefall 一手资料归档 | Upstream Sources

- **类型：** repo
- **维护者：** walidboulanouar（官方 GitHub owner）
- **链接：** https://github.com/walidboulanouar/freefall
- **官网：** https://freefall.run/
- **原文：** https://github.com/walidboulanouar/freefall/blob/2a563a4d4ed8cb9bc462d7e97de3753e4363d534/README.md
- **许可证：** [MIT](https://github.com/walidboulanouar/freefall/blob/2a563a4d4ed8cb9bc462d7e97de3753e4363d534/LICENSE)
- **核对版本：** `2a563a4d4ed8cb9bc462d7e97de3753e4363d534`；README 标注 v0.3.0（2026-12-17）。
- **核对范围：** 官方 README 的安装、平台限制、运行模式、模型、隐私与安全说明；结合官网示例和固定版本的会话、规划与分发代码核对。未执行安装或桌面动作。
- **通读：** 已完成
- **节点：** [Freefall](../../wiki/entities/freefall.md)

## 源码索引

- [会话](https://github.com/walidboulanouar/freefall/blob/2a563a4d4ed8cb9bc462d7e97de3753e4363d534/src/freefall/server/session.py)：接收输入、协调任务以及处理确认回复。
- [执行循环](https://github.com/walidboulanouar/freefall/blob/2a563a4d4ed8cb9bc462d7e97de3753e4363d534/src/freefall/brain/loop.py)：读取画面、接收流式计划、分发动作与识别重复拒绝。
