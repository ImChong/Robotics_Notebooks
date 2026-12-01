# RoboAgentLab 官方代码归档

- **代码：** <https://github.com/RoboAgentLab/RoboAgentLab>
- **核查版本：** [fa4cea0e](https://github.com/RoboAgentLab/RoboAgentLab/blob/fa4cea0e59921be6d56d90f153972eb9cfa7cb25/packages/embodied/README.md)，2026-12-01。
- **许可：** [主仓 Apache-2.0](https://github.com/RoboAgentLab/RoboAgentLab/blob/fa4cea0e59921be6d56d90f153972eb9cfa7cb25/LICENSE)，随仓保留 [Pi 上游的 MIT 文本](https://github.com/RoboAgentLab/RoboAgentLab/blob/fa4cea0e59921be6d56d90f153972eb9cfa7cb25/LICENSE-MIT)，其他依赖另核对。
- **源码入口：** [ManiSkill 扩展](https://github.com/RoboAgentLab/RoboAgentLab/blob/fa4cea0e59921be6d56d90f153972eb9cfa7cb25/packages/embodied/src/robots/maniskill/index.ts#L586) 注册控制和观测能力；[`move`](https://github.com/RoboAgentLab/RoboAgentLab/blob/fa4cea0e59921be6d56d90f153972eb9cfa7cb25/packages/embodied/src/robots/maniskill/index.ts#L962) 请求环境端并更新本地观测，[`observe`](https://github.com/RoboAgentLab/RoboAgentLab/blob/fa4cea0e59921be6d56d90f153972eb9cfa7cb25/packages/embodied/src/robots/maniskill/index.ts#L993) 将图像与状态返回会话；同文件的 code mode 在注册过的原语接口上执行程序。
- **验证边界：** 源码静态核对。未安装服务、调用模型、连接真机或重跑论文实验。
