# 消息确认与处理语义：Kafka、RabbitMQ 官方文档

- **来源：** [Apache Kafka 4.1 Design: Message Delivery Semantics](https://kafka.apache.org/41/design/design/#message-delivery-semantics) · [RabbitMQ Consumer Acknowledgements and Publisher Confirms](https://www.rabbitmq.com/docs/confirms)
- **核对范围：** Kafka 4.1 消息交付语义及事务范围，RabbitMQ 生产者确认与消费者 ACK 的独立性、重投及批量确认。
- **通读：** 已完成

Kafka 事务能把 Kafka 内部读偏移与写输出协调起来，写外部系统仍需配合。RabbitMQ 的 confirm 说明生产侧接收，消费 ACK 才允许移除交付项；二者不构成跨系统的一笔提交。

对 wiki 的映射：[消息队列可靠性](../../wiki/concepts/message-queue-reliability.md)。
