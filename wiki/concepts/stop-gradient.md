---
type: concept
status: complete
updated: 2026-12-25
tags: [automatic-differentiation, backpropagation, gradient-flow, robot-learning]
summary: "Stop-gradient 保留前向张量值，并在指定计算边上阻断梯度。这个边界决定具身学习中的目标、损失权重和模块接口会受哪些损失影响。"
original:
  - ../../sources/sites/stop-gradient-framework-docs.md
sources:
  - ../../sources/sites/stop-gradient-framework-docs.md
  - ../../sources/papers/cmp_arxiv_2608_03234.md
  - ../../sources/papers/hitac_wam_arxiv_2608_19574.md
  - ../../sources/papers/mm_future_arxiv_2609_20377.md
  - ../../sources/papers/roll_jepa_arxiv_2612_37438.md
  - ../../sources/papers/taco_arxiv_2607_02840.md
  - ../../sources/papers/worldscape_policy_2_arxiv_2607_18840.md
related:
  - ./backpropagation.md
  - ./functional-taxonomy-world-models.md
  - ../methods/pi0-policy.md
---

# Stop-gradient（停止梯度）

## 一句话定义

Stop-gradient（停止梯度）将输入的数值原样交给下游计算，并在自动微分时把该输入当作常量。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| AD | Automatic Differentiation | 按计算图的局部规则组合导数 |
| JVP | Jacobian–Vector Product | 前向模式将局部雅可比乘以输入切向量 |
| VJP | Vector–Jacobian Product | 反向模式把下游传回的向量乘以局部雅可比 |

## 为什么重要

同一个编码器输出可以同时供表征损失和动作头使用。给动作头的输入加 stop-gradient，动作头仍读到当前表征，动作损失的梯度在该连接处停止。表征损失仍沿自己的路径训练编码器。指定这条边就能控制谁使用一个值、哪些损失能通过它更新上游。

## 核心原理

记输入为 $x$，停止梯度为 $\operatorname{sg}$，自动微分采用的局部雅可比为 $J_{\mathrm{AD}}$。

$$
\operatorname{sg}(x) \overset{\text{前向}}{=} x,\qquad
J_{\mathrm{AD}}[\operatorname{sg}](x)=0.
$$

JVP 的切向量和 VJP 回传的梯度在这条边上的贡献都为零。每次前向仍按当前输入取值，因此跨两次前向做数值差分会得到恒等映射的导数。式中的零是该操作为自动微分指定的规则。

```mermaid
flowchart LR
    Z["编码器输出 z"] --> R["表征损失"]
    Z --> S["sg(z)"]
    S --> A["动作头"]
    A --> L["动作损失"]
    R -. 梯度 .-> Z
    L -. 梯度 .-> A
    A -. 梯度到此为止 .-> S
```

实线表示前向数值，虚线表示反向梯度。共享参数还可能经其他支路收到同一个损失的梯度，检查时要从损失走到参数，逐条确认路径。

## 工程实践

JAX 使用 `jax.lax.stop_gradient(x)`，PyTorch 使用 `x.detach()`。下面的乘法中，$x$ 的一条分支参与求导，另一条分支提供常量乘数。

```python
import jax


def objective(x):
    return x * jax.lax.stop_gradient(x)


value, gradient = jax.value_and_grad(objective)(2.0)
print(float(value), float(gradient))  # 4.0 2.0
```

排查多损失训练时，先列出各损失允许更新的参数，再分别检查单项损失的梯度。PyTorch 可用 `torch.autograd.grad(loss, inputs, allow_unused=True, materialize_grads=False)` 检查待训练参数。未连通的输入得到 `None`，连通后的导数也可能恰好为零。

### 具身学习用例

| 用例 | 停止梯度的位置与作用 |
|---|---|
| [CMP](../entities/paper-cmp.md) | 运动先验的上下文权重作为残差适配损失的系数。对权重停止梯度，把该项损失的更新留给残差适配器。 |
| [HiTac-WAM](../entities/paper-hitac-wam.md) | 形变和滑移头读取上游接触特征或形变预测作为条件，在这些条件边上限制下游损失回传。 |
| [MM-Future](../entities/paper-mm-future.md) | 轨迹评分器读取提议和配对的未来 token。评分损失在生成输出接入评分器的位置停止回传。 |
| [Roll-JEPA](../entities/paper-roll-jepa.md) | 完整模型允许未来特征损失更新目标侧表征。表 7 的消融切断这条目标侧路径，LIBERO-Plus 在该配置下从 79.0% 降到 69.9%。 |
| [TACO](../entities/paper-taco-tactile-wm-vla-posttrain.md) | 论文 v1 附录 B.6 在视觉语言骨干的前缀表示进入动作专家前停止梯度，将触觉动作损失留给动作专家和相应编码器。 |
| [WorldScape Policy 2.0](../entities/paper-worldscape-policy-2.md) | 语义强制将归一化 T5 事件嵌入作为固定目标，梯度沿预测侧传播。 |

## 局限与风险

- **位置决定训练范围。** 在动作头入口处停止梯度，动作头参数可由该损失更新。在动作头输出处停止梯度，该路径对动作头和上游参数的更新都会被切断。
- **参数和图的设置各有作用范围。** PyTorch 的 `requires_grad_(False)` 作用于叶子参数，`torch.no_grad()` 控制一段代码的反向图记录。对参数是否更新的核查还需检查优化器的参数组和当前梯度。
- **注意共享存储。** PyTorch 的 `detach()` 和原张量共享存储。需要独立、可改写的快照时使用 `x.detach().clone()`。

## 关联页面

- [反向传播](./backpropagation.md) — 沿计算图用链式法则累积梯度。
- [世界模型功能分类](./functional-taxonomy-world-models.md) — 预测表征接入下游规划器的案例。
- [π₀ 策略](../methods/pi0-policy.md) — 视觉语言骨干与动作专家的训练接口。
- [模型架构纵深路线](../../roadmap/depth-model-architecture.md) — Stage 4 的多模态基座训练边界。

## 参考来源

- 框架规则和 API 核对范围。[PyTorch 与 JAX 官方文档归档](../../sources/sites/stop-gradient-framework-docs.md)
- 权重与预测条件的证据。[CMP](../../sources/papers/cmp_arxiv_2608_03234.md) · [HiTac-WAM](../../sources/papers/hitac_wam_arxiv_2608_19574.md) · [MM-Future](../../sources/papers/mm_future_arxiv_2609_20377.md)
- 目标特征与动作适应的证据。[Roll-JEPA 表 7](../../sources/papers/roll_jepa_arxiv_2612_37438.md) · [TACO 归档](../../sources/papers/taco_arxiv_2607_02840.md) · [TACO v1 附录 B.6](https://arxiv.org/html/2607.02840v1#A2.SS6) · [WorldScape Policy 2.0](../../sources/papers/worldscape_policy_2_arxiv_2607_18840.md)

## 推荐继续阅读

- [JAX Autodiff Cookbook 的停止梯度示例](https://docs.jax.dev/en/latest/301/cookbook.html#stopping-gradients)
- [PyTorch Autograd mechanics 的局部梯度控制](https://docs.pytorch.org/docs/2.9/notes/autograd.html#locally-disabling-gradient-computation)
