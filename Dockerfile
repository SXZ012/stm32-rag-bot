# STM32 RAG 问答机器人 Docker 镜像
# 基于 Python 3.11 轻量版

FROM python:3.11-slim

# 设置工作目录
WORKDIR /app

# 先复制依赖文件（利用 Docker 缓存层，只有 requirements.txt 变了才重装依赖）
COPY requirements.txt .

# 安装 Python 依赖
# --no-cache-dir 不缓存下载的包，减小镜像体积
RUN pip install --no-cache-dir -r requirements.txt

# 复制源代码
COPY preprocess.py .
COPY rag_engine.py .
COPY app.py .
COPY stm32f4_manual.pdf .

# 创建向量数据库存储目录
RUN mkdir -p chroma_db

# 声明端口（Streamlit 默认 8501）
EXPOSE 8501

# 启动命令
# API_KEY 通过 docker run -e API_KEY=xxx 传入，不写入镜像
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0"]
