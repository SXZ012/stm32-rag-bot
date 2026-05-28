"""
PDF 预处理 + 向量化脚本
======================
功能：加载 STM32F4 参考手册 PDF → 提取文本 → 分块 → 向量化 → 存入 ChromaDB
运行方式：python preprocess.py
"""

import os
import sys
import time
import logging
import fitz  # PyMuPDF，用于读取 PDF 文件

# LangChain 文本分块器，能把长文档切成小块
from langchain_text_splitters import RecursiveCharacterTextSplitter

# sentence-transformers 用于把文字变成向量（电脑能理解的数字）
from sentence_transformers import SentenceTransformer

# ChromaDB 是向量数据库，负责存储和检索向量
import chromadb
from chromadb.config import Settings

# ==================== 日志配置 ====================
# 设置日志格式和级别，方便排查问题
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ==================== 配置常量 ====================
PDF_PATH = "stm32f4_manual.pdf"  # PDF 文件路径（和脚本放在同一目录下）
CHROMA_DB_PATH = "./chroma_db"  # 向量数据库存放目录
CHUNK_SIZE = 500  # 每个文本块最多 500 个字符
CHUNK_OVERLAP = 50  # 相邻文本块之间重叠 50 个字符（避免关键信息被切断）
# 嵌入模型名称，这个模型支持中文和多种语言，效果比较好
EMBEDDING_MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
COLLECTION_NAME = "stm32_manual"  # ChromaDB 中的集合名称


def load_pdf(pdf_path: str) -> list[dict]:
    """加载 PDF 文件，提取每一页的文本和页码。

    参数:
        pdf_path: PDF 文件的路径

    返回:
        一个列表，每个元素是一个字典：{"page": 页码, "text": 该页的文本}
    """
    logger.info(f"正在加载 PDF 文件：{pdf_path}")

    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"找不到 PDF 文件：{pdf_path}，请确保文件存在于当前目录。")

    doc = fitz.open(pdf_path)
    pages = []

    # 逐页读取
    for page_num in range(len(doc)):
        page = doc.load_page(page_num)
        text = page.get_text()  # 提取当前页的纯文本

        if text.strip():  # 只保留有内容的页面（跳过完全空白的页）
            pages.append({
                "page": page_num + 1,  # 页码从 1 开始（人类习惯）
                "text": text,
            })

    doc.close()
    logger.info(f"PDF 加载完成，共提取 {len(pages)} 个有内容的页面。")
    return pages


def split_text(pages: list[dict], chunk_size: int = 500, chunk_overlap: int = 50) -> list[dict]:
    """将每一页的长文本切分成更小的块。

    为什么要分块？
    - 大模型的上下文窗口有限，不能一次塞太多字
    - 小块更容易被准确检索到相关内容

    参数:
        pages: load_pdf() 返回的页面列表
        chunk_size: 每个文本块最大字符数
        chunk_overlap: 相邻块之间重叠的字符数

    返回:
        文本块列表，每个元素：{"text": 文本内容, "page": 来源页码}
    """
    logger.info(f"正在切分文本（chunk_size={chunk_size}, overlap={chunk_overlap}）...")

    # RecursiveCharacterTextSplitter 会按段落 → 句子 → 字符的顺序智能切分
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", "。", ".", " ", ""],  # 切分优先级：段落 > 换行 > 句号 > 空格
        length_function=len,
    )

    chunks = []
    for page_data in pages:
        page_text = page_data["text"]
        page_num = page_data["page"]

        # 调用 LangChain 切分器
        page_chunks = splitter.split_text(page_text)

        for chunk_text in page_chunks:
            if chunk_text.strip():
                chunks.append({
                    "text": chunk_text,
                    "page": page_num,
                })

    logger.info(f"文本切分完成，共生成 {len(chunks)} 个文本块。")
    return chunks


def create_embeddings(chunks: list[dict], model_name: str) -> list[list[float]]:
    """用 sentence-transformers 模型把所有文本块转成向量。

    什么是向量？
    - 就是把一段文字变成一个包含几百个数字的列表
    - 意思相近的文字，它们的向量在数学上也更接近
    - 这样就能用数学方法查找"和问题最相关的文字"

    参数:
        chunks: 文本块列表
        model_name: HuggingFace 上的嵌入模型名称

    返回:
        向量列表，每个向量是 384 维的浮点数列表
    """
    logger.info(f"正在加载嵌入模型：{model_name}（首次使用会自动下载，约 470MB）...")
    model = SentenceTransformer(model_name)

    # 提取所有文本
    texts = [chunk["text"] for chunk in chunks]
    logger.info(f"正在为 {len(texts)} 个文本块生成向量...")

    start_time = time.time()
    embeddings = model.encode(
        texts,
        show_progress_bar=True,  # 显示进度条
        batch_size=32,  # 每批处理 32 条
    )
    elapsed = time.time() - start_time
    logger.info(f"向量生成完成，耗时 {elapsed:.1f} 秒。")

    return embeddings.tolist()  # numpy 数组 → Python 列表


def store_to_chromadb(chunks: list[dict], embeddings: list[list[float]], db_path: str):
    """将文本块和对应的向量存入 ChromaDB。

    ChromaDB 是一个轻量级向量数据库，数据保存在本地磁盘。
    每条记录包含：
    - id: 唯一标识符
    - embedding: 向量（用于相似度检索）
    - document: 原始文本（检索时返回）
    - metadata: 附加信息（如页码）

    参数:
        chunks: 文本块列表
        embeddings: 对应的向量列表
        db_path: 数据库存储路径
    """
    logger.info(f"正在将数据存入 ChromaDB（路径：{db_path}）...")

    # 创建 ChromaDB 客户端（持久化模式）
    client = chromadb.PersistentClient(path=db_path)

    # 如果集合已存在，先删除再重建（全量更新）
    try:
        client.delete_collection(COLLECTION_NAME)
        logger.info(f"已删除旧集合 '{COLLECTION_NAME}'。")
    except Exception:
        pass  # 集合不存在就不用删

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"description": "STM32F4 参考手册向量索引"},
    )

    # 逐条添加（批量添加一次性内存占用太大）
    batch_size = 100
    total = len(chunks)
    for i in range(0, total, batch_size):
        batch_end = min(i + batch_size, total)
        batch_chunks = chunks[i:batch_end]
        batch_embeddings = embeddings[i:batch_end]

        collection.add(
            ids=[f"chunk_{j}" for j in range(i, batch_end)],
            documents=[c["text"] for c in batch_chunks],
            embeddings=batch_embeddings,
            metadatas=[{"page": c["page"], "source": "stm32f4_manual.pdf"} for c in batch_chunks],
        )

        progress = (batch_end / total) * 100
        logger.info(f"  存入进度：{batch_end}/{total}（{progress:.1f}%）")

    logger.info(f"ChromaDB 存储完成！共 {total} 条记录。")
    logger.info(f"数据库路径：{os.path.abspath(db_path)}")


def check_chromadb_exists(db_path: str) -> bool:
    """检查 ChromaDB 是否已经初始化过。

    参数:
        db_path: 数据库路径

    返回:
        True 表示数据库已存在且有数据
    """
    if not os.path.exists(db_path):
        return False

    try:
        client = chromadb.PersistentClient(path=db_path)
        collections = client.list_collections()
        for col in collections:
            if col.name == COLLECTION_NAME and col.count() > 0:
                return True
    except Exception:
        pass

    return False


def main():
    """主流程：串联 PDF 加载 → 分块 → 向量化 → 存储 四个步骤。"""
    logger.info("=" * 50)
    logger.info("STM32 PDF 预处理 + 向量化工具")
    logger.info("=" * 50)

    # 第 0 步：检查是否已处理过
    if check_chromadb_exists(CHROMA_DB_PATH):
        print(f"\n⚠️  检测到 ChromaDB 目录已存在且包含数据：{os.path.abspath(CHROMA_DB_PATH)}")
        user_input = input("是否重新处理？这将覆盖现有数据。(y/n): ").strip().lower()
        if user_input != "y":
            logger.info("用户选择跳过预处理，程序退出。")
            sys.exit(0)

    try:
        # 第 1 步：加载 PDF
        pages = load_pdf(PDF_PATH)

        # 第 2 步：文本分块
        chunks = split_text(pages, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)

        # 第 3 步：生成向量
        embeddings = create_embeddings(chunks, EMBEDDING_MODEL_NAME)

        # 第 4 步：存入向量数据库
        store_to_chromadb(chunks, embeddings, CHROMA_DB_PATH)

        logger.info("=" * 50)
        logger.info("✅ 预处理完成！现在可以运行 app.py 启动问答机器人了。")
        logger.info("=" * 50)

    except FileNotFoundError as e:
        logger.error(str(e))
        sys.exit(1)
    except Exception as e:
        logger.error(f"预处理过程中出现错误：{e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
