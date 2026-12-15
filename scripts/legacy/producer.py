"""
生产者：把待入库的文件路径作为消息投递到 RabbitMQ
职责单一——只管投递，不做任何解析和入库
"""
import os
import json
import pika

RABBIT_URL = os.environ.get("RABBITMQ_URL", "amqp://admin:admin123@rabbitmq:5672/%2F")
QUEUE_NAME = "ingest_queue"

def get_channel():
    """建立连接 + 声明队列（幂等：不存在则创建，存在则直接复用）"""
    connection = pika.BlockingConnection(pika.URLParameters(RABBIT_URL))
    channel = connection.channel()
    channel.queue_declare(queue=QUEUE_NAME, durable=True)
    return connection, channel

def send_file(file_path: str):
    connection, channel = get_channel()
    channel.basic_publish(
        exchange="",                      # 使用默认交换机，routing_key 即队列名
        routing_key=QUEUE_NAME,
        body=json.dumps({"file_path": file_path}, ensure_ascii=False),
        properties=pika.BasicProperties(delivery_mode=2),  # 消息持久化到磁盘
    )
    connection.close()
    print(f"[producer] 已投递: {file_path}")

if __name__ == "__main__":
    # 待投递的文件列表（按你的实际路径增删）
    files_to_ingest = [
        "/app/data/corpus.txt",
    ]
    for fp in files_to_ingest:
        if not os.path.exists(fp):
            print(f"[producer] 跳过（文件不存在）: {fp}")
            continue
        send_file(fp)
    print(f"[producer] 全部投递完成，共 {len(files_to_ingest)} 个任务")
