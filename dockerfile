# PyTorch 官方镜像：自带 CUDA 12.4 + cuDNN 9 + GPU 版 torch
FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime

WORKDIR /app

# 系统依赖
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc g++ curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

# 不装 torch（镜像自带 GPU 版），只装其余依赖
RUN pip install --no-cache-dir -r requirements.txt \
    -i https://pypi.tuna.tsinghua.edu.cn/simple

# zhconv 只有源码包，且环境里 kernels/huggingface_hub 冲突导致源码构建必炸
# → 绕过 pip 构建，直接把纯 Python 模块拷进 site-packages
RUN pip download zhconv==1.4.3 --no-deps -d /tmp/zh \
 && tar xzf /tmp/zh/zhconv-1.4.3.tar.gz -C /tmp \
 && cp -r /tmp/zhconv-1.4.3/zhconv $(python -c "import site; print(site.getsitepackages()[0])") \
 && rm -rf /tmp/zh /tmp/zhconv-1.4.3

# 国内镜像下载 HuggingFace 模型
ENV HF_ENDPOINT=https://hf-mirror.com
ENV HF_HOME=/app/models

# ★★ 核心修复：全部 Python 依赖放进【同一个 pip 事务】
# pip 先为所有包生成元数据、再统一安装 —— jieba 构建 egg_info 时
# kernels 尚未装入环境，entry-point 扫描不会触发 ImportError
# hub 保持 <1.0（绕开 1.x 的 httpx 解压 bug）
RUN pip install --no-cache-dir \
    "transformers>=4.46,<5" \
    "sentence-transformers>=3.3,<4" \
    "huggingface_hub>=0.34,<1.0" \
    jieba FlagEmbedding \
    -i https://pypi.tuna.tsinghua.edu.cn/simple

# HF_HUB_CACHE 指到 /tmp：避免下载缓存被 HF_HOME 带进镜像
# RUN HF_HUB_CACHE=/tmp/hf_cache python -c "\
# from huggingface_hub import snapshot_download; \
# snapshot_download('BAAI/bge-large-zh-v1.5', \
# local_dir='/app/models/bge-large-zh-v1.5', \
# endpoint='https://hf-mirror.com')" \
#     && rm -rf /tmp/hf_cache

# 保险：直接补齐容易缺失的 1_Pooling 配置文件
RUN mkdir -p /app/models/bge-large-zh-v1.5/1_Pooling \
    && curl -fL -o /app/models/bge-large-zh-v1.5/1_Pooling/config.json \
    https://hf-mirror.com/BAAI/bge-large-zh-v1.5/resolve/main/1_Pooling/config.json

COPY . .

CMD ["bash"]
