"""worker.py —— 只负责：收消息 → 调入库 → ack/nack"""
import json
import os
import time
import traceback

import pika
from ingest_core import process_file
from migrate import run_migrations
from cache import clear_cache

RABBIT_URL = os.environ.get("RABBITMQ_URL", "amqp://admin:admin123@rabbitmq:5672/%2F")
QUEUE_NAME = "ingest_queue"

def get_channel(retries=10, delay=3):
    """建立连接 + 声明队列（幂等）。带重试：容忍 RabbitMQ 启动慢/端口未就绪"""
    last_err = None
    for i in range(retries):
        try:
            connection = pika.BlockingConnection(pika.URLParameters(RABBIT_URL))
            channel = connection.channel()
            channel.queue_declare(queue=QUEUE_NAME, durable=True)
            return connection, channel
        except pika.exceptions.AMQPConnectionError as e:
            last_err = e
            print(f"[worker] RabbitMQ 未就绪，{delay}s 后重试（{i+1}/{retries}）", flush=True)
            time.sleep(delay)
    raise RuntimeError(f"连接 RabbitMQ 失败，已重试 {retries} 次") from last_err

def callback(ch, method, body):
    msg = json.loads(body)
    file_path = msg["file_path"]
    print(f"[worker] 收到任务: {file_path}", flush=True)
    try:
        n = process_file(file_path)
        print(f"[worker] 完成: {file_path}（{n} 个块）", flush=True)
        if n > 0:
            clear_cache()   # 只有知识库真的变了，缓存才失效
        ch.basic_ack(delivery_tag=method.delivery_tag)
    except Exception:
        traceback.print_exc()
        ch.basic_nack(delivery_tag=method.delivery_tag, requeue=False)

run_migrations()
connection, channel = get_channel()
channel.basic_qos(prefetch_count=1)
channel.basic_consume(queue=QUEUE_NAME, on_message_callback=callback, auto_ack=False)
print("[worker] 启动，等待任务...", flush=True)
channel.start_consuming()
