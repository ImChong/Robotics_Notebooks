---
type: entity
project_id: jenkins
official_url: https://www.jenkins.io/
tags: [cicd, devops, automation, systems-engineering]
status: complete
updated: 2026-12-12
related:
  - ../concepts/container-orchestration-cicd.md
sources:
  - ../../sources/sites/last500-20261212-0057-jenkins.md
  - ../../sources/sites/jenkins-official-docs.md
  - ../../sources/repos/jenkins.md
summary: "Jenkins 是可扩展的开源自动化服务器；Pipeline 以代码定义构建、测试和交付流程。"
original: ../../sources/sites/last500-20261212-0057-jenkins.md
---

# Jenkins：持续集成与交付自动化

## 一句话定义

Jenkins 是开源自动化服务器，Pipeline 插件将构建、测试和交付过程定义为可版本管理的代码。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| CI | Continuous Integration | 持续集成 |
| CD | Continuous Delivery / Deployment | 持续交付 / 持续部署 |
| SCM | Source Code Management | 源代码管理 |
| DSL | Domain-Specific Language | Pipeline 领域专用语言 |

## 为什么重要

官方说明推荐将 Jenkinsfile 与项目源码同存；Jenkins 在 multibranch 作业中从分支读取流水线定义，阶段成功条件仍需在代码里声明。

## 核心机制

Pipeline 可写入仓库中的 Jenkinsfile；支持 Declarative 与 Scripted 两种语法，stage 组织阶段，step 执行任务。插件扩展工具集成。变更触发需配置 webhook、SCM 轮询等；cron 则按计划触发。持续交付可以在生产部署前等待人工审批。

### 典型流程

```mermaid
flowchart TD
  A["代码变更"] --> B["已配置的触发器"]
  B --> C["Jenkins Pipeline"]
  C --> D["构建"]
  D --> E["测试"]
  E --> G["可选人工审批"]
  G --> F["交付或部署"]
```

上图为示意，审批的位置取决于实际流水线配置；Jenkins 不保证自动配置每个阶段。

## 源码运行时序图

以下仅覆盖已核查的独立 WAR **启动入口**，不是 Pipeline 任务执行链。源码见 [executable.Main](https://github.com/jenkinsci/jenkins/blob/master/war/src/main/java/executable/Main.java)。

```mermaid
sequenceDiagram
  participant U as 用户
  participant M as executable.Main
  participant W as winstone.Launcher
  U->>M: java -jar jenkins.war
  M->>M: 校验 Java 版本并准备 WAR 参数
  M->>M: 提取 winstone.jar 并加载 Launcher
  M->>W: 反射调用 main
```

## 工程实践

将构建、测试与发布放在可分别审计的阶段；固定插件版本和执行 agent，再比较分支运行产物。

## 局限与风险

- 可以将代码、容器和模型制品的构建与测试接入同一流水线；具体依赖所安装插件和执行环境。
- 机器人真机发布仍需单独的仿真、硬件和安全门禁；构建通过不代表真机安全。
- 官方核心代码开放；Pipeline 功能由插件提供。本文尚未核实 Pipeline 插件的源码执行链。
- **草稿：** Jenkinsfile 和语法参考全文、Pipeline 插件源码及实际运行验证尚未完成。

## 关联页面

- [容器编排与 CI/CD](../concepts/container-orchestration-cicd.md)
- [Coding Agent 验证闭环 / Evidence-Based Verification Loops for Coding Agents](../methods/coding-agent-verification-loops.md)：通过代码化 Pipeline 自动执行构建与测试门禁，为软件变更与编码代理交付提供回归验证。
- [Robot Software System Integration · 机器人软件系统集成](../methods/robot-software-integration.md)：承担机器人软件仓库的自动化编译、集成测试与持续交付流水线编排。

## 参考来源

- [一手原文核对](../../sources/sites/last500-20261212-0057-jenkins.md)：官方说明推荐将 Jenkinsfile 与项目源码同存；Jenkins 在 multibranch 作业中从分支读取流水线定义，阶段成功条件仍需在代码里声明。

- [Jenkins 官方文档归档](../../sources/sites/jenkins-official-docs.md)
- [Jenkins 源码归档](../../sources/repos/jenkins.md)

## 推荐继续阅读

- [来源原文](https://www.jenkins.io/doc/book/pipeline/jenkinsfile/)
