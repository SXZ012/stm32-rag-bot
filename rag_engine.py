"""
RAG 核心问答引擎
================
负责：接收用户问题 → 向量检索 → 拼接 Prompt → 调用大模型 → 返回答案
"""

import os
import re
import time
import logging
import yaml
from typing import Optional

# sentence-transformers 嵌入模型
from sentence_transformers import SentenceTransformer

# ChromaDB 向量数据库客户端
import chromadb
from chromadb.config import Settings

# OpenAI 兼容客户端（用于调用智谱 GLM-4-Flash）
from openai import OpenAI

# BM25 关键词检索（弥补向量检索对技术术语不敏感的短板）
from rank_bm25 import BM25Okapi

logger = logging.getLogger(__name__)

# 嵌入模型名称（和 preprocess.py 保持一致）
EMBEDDING_MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
# ChromaDB 集合名称
COLLECTION_NAME = "stm32_manual"
# ChromaDB 存储路径
CHROMA_DB_PATH = "./chroma_db"
# DeepSeek API 地址（兼容 OpenAI 接口）
ZHIPU_BASE_URL = "https://api.deepseek.com"
# 大模型名称
LLM_MODEL = "deepseek-reasoner"


# ==================== 分词器 ====================
def tokenize(text: str) -> list[str]:
    """将文本拆分为 token 列表，专为技术手册优化。

    分词策略（同时照顾中文和技术术语）：
    1. 用正则提取所有"有意义的单元"：
       - 连续的数字/字母/下划线/点号 → 如 GPIOFEN, 0x40021400, AHB1
       - 单个中文字符 → 因为中文没有空格分隔，逐字拆分
    2. 对字母数字串，额外拆分大小写/数字边界：
       - GPIOFEN → [gpiofen, gpiof, en]   ← 这样搜 GPIOF 也能命中 GPIOFEN
       - AHB1ENR → [ahb1enr, ahb, 1, enr]
       - 为什么要拆？寄存器名常把缩写拼一起（GPIO+Port+EN），
         用户只搜"GPIOF"，不拆就匹配不到"GPIOFEN"

    参数:
        text: 原始文本

    返回:
        token 列表，如 ['gpiofen', 'gpiof', 'en', '时', '钟', ...]
    """
    raw_tokens = re.findall(r"[a-zA-Z0-9_\.]+|[一-鿿]|[^\s\w]", text)
    result = []

    for token in raw_tokens:
        token_lower = token.lower()
        result.append(token_lower)  # 原始 token

        # 如果是纯字母数字组成的 token（非标点），尝试拆分
        # 拆分策略（三级，逐级展开）：
        # 1. 大小写边界：GPIOFEN（全大写时无效）→ 等待下一级
        # 2. 字母↔数字边界：AHB1ENR → [AHB, 1, ENR]
        # 3. 下划线边界：RCC_AHB1ENR → [RCC, AHB1ENR]
        # 4. 前缀子串（关键！）：GPIOFEN → [gpi, gpio, gpiof, gpiofe]
        #    解决"全大写缩写词"的匹配问题（GPIOF搜GPIOFEN）
        if re.match(r'^[a-zA-Z0-9_\.]+$', token):
            # 大小写切换处插入空格
            expanded = re.sub(r'(?<=[a-z])(?=[A-Z])', ' ', token)
            expanded = re.sub(r'(?<=[A-Z])(?=[A-Z][a-z])', ' ', expanded)
            # 字母↔数字边界
            expanded = re.sub(r'(?<=[a-zA-Z])(?=\d)', ' ', expanded)
            expanded = re.sub(r'(?<=\d)(?=[a-zA-Z])', ' ', expanded)
            # 下划线也当分隔符处理
            expanded = expanded.replace('_', ' ')
            expanded = expanded.replace('.', ' ')

            sub_tokens = expanded.split()
            if len(sub_tokens) > 1:
                for st in sub_tokens:
                    st_lower = st.lower()
                    if st_lower and st_lower != token_lower:
                        result.append(st_lower)

            # 对较长的 token（>=5字符），生成前缀子串
            # 例：GPIOFEN → 追加索引 [gpiof, gpiofe, gpiofen(已有)]
            # 这样搜"GPIOF"就能命中
            tl = token_lower
            if len(tl) >= 5:
                # 从第3个字符开始，每个长度都加一个前缀（避免太短的如"gp"）
                for i in range(3, len(tl)):
                    prefix = tl[:i]
                    if prefix not in result:
                        result.append(prefix)

    return result


# ==================== 配置加载 ====================
# 从 config.yaml 加载芯片相关配置（外设知识库、术语映射、模块扩展规则）
# 换芯片/换手册时只需修改 config.yaml，无需改动此文件
def _load_config():
    config_path = os.path.join(os.path.dirname(__file__), "config.yaml")
    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    logger.warning("config.yaml 未找到，使用空配置。请运行 preprocess.py 前创建配置文件。")
    return {}

_config = _load_config()

# 中→英术语映射（从 config.yaml 加载，BM25 搜索时自动把中文术语替换为英文）
CN_TO_EN_TERMS = _config.get("term_mapping", {})

# 外设知识库（从 config.yaml 加载，自动注入 prompt 防止模型读错内存映射表）
PERIPHERAL_KNOWLEDGE = _config.get("peripherals", {})

# 外设别名映射（处理大小写和常见缩写）
PERIPHERAL_ALIASES = {
    "USB_OTG_FS": ["USB OTG FS", "OTG_FS", "OTG FS", "USB FS"],
    "USB_OTG_HS": ["USB OTG HS", "OTG_HS", "OTG HS", "USB HS"],
}


def expand_query_for_bm25(query: str) -> str:
    """把查询中的中文术语替换为英文，让 BM25 能匹配英文手册内容。

    例：'SYSCFG寄存器的基地址' → 'SYSCFG register base address memory map 0x4001 0x4002'

    保留中文原文是因为有些内容（如寄存器名 GPIOFEN）本身就在手册里。

    参数:
        query: 用户原始查询

    返回:
        中英混合的查询字符串
    """
    result = query
    for cn, en in CN_TO_EN_TERMS.items():
        if cn in result:
            result = result.replace(cn, f"{en} {cn}")

    # 英文术语→中文反向补充（从 config.yaml 的 reverse_term_mapping 加载）
    # 用户输入 "GPIOF的clock enable在哪个register" 时，CN_TO_EN 不触发
    # 检测英文词，补上中文同义词
    reverse_map = _config.get("reverse_term_mapping", {})
    augmented_query = result
    for en, cn in reverse_map.items():
        if en.lower() in result.lower():
            augmented_query += f" {cn}"
    # 用增强后的 query 来检查后续扩展条件
    check_query = query + " " + augmented_query

    # 模块扩展：根据 config.yaml module_expansions 中的触发词自动注入关键词
    module_expansions = _config.get("module_expansions", {})
    for mod_name, mod_config in module_expansions.items():
        triggers = mod_config.get("triggers", [])
        if not any(kw in check_query for kw in triggers):
            continue
        keywords = mod_config.get("keywords", [])
        if isinstance(keywords, str):
            keywords = [keywords]
        for kw_line in keywords:
            result += " " + kw_line

    return result


# RRF 融合参数
# k=60 是学术界常用的常数，表示"排名靠前的结果权重下降较慢"
RRF_K = 60


class RAGEngine:
    """RAG 问答引擎，负责从 PDF 中检索内容并调用大模型生成回答。

    使用方式：
        engine = RAGEngine()
        answer = engine.generate("STM32F4 的 GPIO 寄存器有哪些？")
    """

    def __init__(self):
        """初始化 RAG 引擎，包括嵌入模型、向量数据库、大模型客户端。"""
        logger.info("正在初始化 RAG 引擎...")

        # 1. 加载嵌入模型（和预处理时用的是同一个，确保向量格式一致）
        logger.info(f"  加载嵌入模型：{EMBEDDING_MODEL_NAME}")
        self.embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)

        # 2. 连接 ChromaDB
        logger.info(f"  连接 ChromaDB：{os.path.abspath(CHROMA_DB_PATH)}")
        self.chroma_client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
        self.collection = self.chroma_client.get_collection(COLLECTION_NAME)
        total_count = self.collection.count()
        logger.info(f"  ChromaDB 中有 {total_count} 条记录。")

        # 2.5 构建 BM25 关键词索引（和向量检索互补）
        # 为什么需要 BM25？向量检索擅长语义相似，但寄存器名（GPIOFEN、AHB1ENR）
        # 这种技术缩写对它来说就是乱码。BM25 直接用词匹配，正好补上这个短板。
        logger.info(f"  构建 BM25 关键词索引...")
        self._build_bm25_index()
        logger.info(f"  BM25 索引构建完成。")

        # 3. 初始化智谱 API 客户端
        api_key = os.environ.get("API_KEY", "")
        if not api_key:
            raise ValueError(
                "未找到 API_KEY 环境变量！\n"
                "请设置环境变量：export API_KEY='你的智谱API密钥'\n"
                "或在 .env 文件中配置后通过 streamlit secrets 加载。"
            )

        logger.info(f"  初始化智谱 API 客户端（base_url={ZHIPU_BASE_URL}）")
        self.llm_client = OpenAI(
            api_key=api_key,
            base_url=ZHIPU_BASE_URL,
        )

        logger.info("RAG 引擎初始化完成。")

    def _build_bm25_index(self):
        """构建 BM25 关键词检索索引。

        从 ChromaDB 中取出所有文档文本，分词后建立倒排索引。
        BM25 会统计每个词在文档中的出现频率，检索时直接匹配关键词。
        """
        # 从 ChromaDB 获取全部文档（不分页，因为预处理的文档数量在可控范围）
        all_data = self.collection.get(
            include=["documents", "metadatas"]
        )
        self._bm25_docs = all_data["documents"]   # 原始文本列表
        self._bm25_metas = all_data["metadatas"]   # 元数据列表（页码等）

        # 对所有文档分词，构建 BM25 需要的 token 列表
        tokenized_docs = [tokenize(doc) for doc in self._bm25_docs]
        self._bm25 = BM25Okapi(tokenized_docs)

    def retrieve(self, query: str, top_k: int = 12) -> tuple[list[str], list[dict], list[float]]:
        """混合检索方法：向量检索 + BM25 关键词检索 → RRF 融合。

        为什么需要混合检索？
        - 向量检索擅长理解"意思相近"（如"时钟使能"和"clock enable"）
        - BM25 擅长精确匹配技术术语（如 GPIOFEN、AHB1ENR）
        - 两者互补：向量管语义，BM25 管术语，RRF 算法把结果融合排序

        参数:
            query: 用户输入的问题
            top_k: 最终返回的结果数量

        返回:
            (文本列表, 元数据列表, 距离/分数列表)
            - 注意：第三个值在混合检索中不是真实向量距离，而是 RRF 得分（越大越好）
        """
        logger.info(f"混合检索开始：'{query}'（top_k={top_k}）")

        # ===== 并行执行：向量检索 + BM25 检索 =====
        search_size = max(top_k * 3, 30)  # 每条路线多取一些，给融合留足候选

        # 路线一：向量检索（语义相似）
        query_embedding = self.embedding_model.encode([query]).tolist()
        vector_results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=search_size,
            include=["documents", "metadatas", "distances"],
        )
        vector_docs = vector_results["documents"][0]
        vector_metas = vector_results["metadatas"][0]

        # 路线二：BM25 关键词检索（术语匹配）
        # 先把中文术语换成英文，让"基地址"能匹配"base address"
        expanded_query = expand_query_for_bm25(query)
        tokenized_query = tokenize(expanded_query)
        logger.info(f"  BM25 扩展查询：{expanded_query}")
        bm25_scores = self._bm25.get_scores(tokenized_query)

        # 找出 BM25 得分最高的 search_size 个文档的索引
        # enumerate → 按得分降序排列 → 取前 search_size 个
        bm25_ranked = sorted(
            enumerate(bm25_scores), key=lambda x: x[1], reverse=True
        )[:search_size]
        bm25_docs = [self._bm25_docs[idx] for idx, _ in bm25_ranked]
        bm25_metas = [self._bm25_metas[idx] for idx, _ in bm25_ranked]

        # ===== RRF 融合（Reciprocal Rank Fusion）=====
        # 原理：每条路线的排名越靠前，RRF 得分越高
        # 两路都排前面的文档 → 得分最高 → 最终胜出
        # 公式：RRF_score = sum(1 / (k + rank_i))  for each retriever
        rrf_scores = {}  # key: 文档在 self._bm25_docs 中的索引, value: RRF 得分
        doc_info = {}    # 同时记录文本和元数据

        # 向量路的排名贡献
        for rank, (doc, meta) in enumerate(zip(vector_docs, vector_metas), 1):
            idx = self._bm25_docs.index(doc) if doc in self._bm25_docs else -1
            rrf_scores[idx] = rrf_scores.get(idx, 0) + 1.0 / (RRF_K + rank)
            doc_info[idx] = (doc, meta)

        # BM25 路的排名贡献
        for rank, (idx, bm25_score) in enumerate(bm25_ranked, 1):
            rrf_scores[idx] = rrf_scores.get(idx, 0) + 1.0 / (RRF_K + rank)
            if idx not in doc_info:
                doc_info[idx] = (self._bm25_docs[idx], self._bm25_metas[idx])

        # 按 RRF 得分降序排列，取 top_k
        ranked_indices = sorted(rrf_scores.keys(), key=lambda i: rrf_scores[i], reverse=True)

        # BM25 兜底机制：BM25 前 10 名中不在 RRF top_k 里的，
        # 保留在结果中（不覆盖 RRF 排序，追加到列表末尾）
        rrf_indices_set = set(ranked_indices[:top_k])
        bm25_boosted = []
        for idx, _ in bm25_ranked[:10]:
            if idx not in rrf_indices_set:
                bm25_boosted.append(idx)
                rrf_indices_set.add(idx)
                logger.info(f"  BM25 兜底：追加 idx={idx} (p{self._bm25_metas[idx].get('page', '?')})")
        # RRF top_k + BM25 兜底项（原先只取 top_k 会把末尾兜底项切掉）
        ranked_indices = ranked_indices[:top_k] + bm25_boosted

        # ===== 相似度重排序 =====
        # RRF 只考虑排名位置，不考虑语义相似度。
        # 对 RRF 候选用向量余弦相似度重新排序。
        # 注：如需更高精度可换 Cross-Encoder（BAAI/bge-reranker-base, ~1.1GB），
        #     当前余弦重排在测试中已达 22/23 通过率，性价比更优。
        rerank_n = min(len(ranked_indices), max(top_k + 5, 15))
        rerank_candidates = ranked_indices[:rerank_n]
        if len(rerank_candidates) > 3:
            cand_docs = [doc_info[idx][0] for idx in rerank_candidates]
            cand_embeddings = self.embedding_model.encode(cand_docs).tolist()
            query_vec = query_embedding[0]
            similarities = []
            for i, idx in enumerate(rerank_candidates):
                cand_vec = cand_embeddings[i]
                dot = sum(a * b for a, b in zip(query_vec, cand_vec))
                similarities.append((idx, dot))
            similarities.sort(key=lambda x: x[1], reverse=True)
            ranked_indices = [idx for idx, _ in similarities]
            logger.info(f"  重排序完成，top3 页码："
                        f"{[self._bm25_metas[idx].get('page','?') for idx in ranked_indices[:3]]}")

        documents = [doc_info[idx][0] for idx in ranked_indices]
        metadatas = [doc_info[idx][1] for idx in ranked_indices]
        final_scores = [rrf_scores.get(idx, 0) for idx in ranked_indices]

        logger.info(f"混合检索完成，来源页码：{[m['page'] for m in metadatas]}")
        logger.info(f"  RRF 得分：{[round(s, 4) for s in final_scores]}")

        return documents, metadatas, final_scores

    def _is_noisy_chunk(self, text: str) -> bool:
        """判断文本块是否为'噪声块'（寄存器 ASCII 表格）。

        判断逻辑：逐行分析。自然语言行有空格分隔的多个单词和小写字母，
        而表格行是缩写/数字/单 token 的排列。

        特别保护：包含频率值（如 168 MHz、4-26 MHz）或时钟关键数据的块，
        即使看起来像图表标签也不过滤，因为这些数据是重要的技术参数。

        参数:
            text: 文本块内容

        返回:
            True 表示是噪声块，应该过滤
        """
        if not text.strip():
            return True

        # 保护包含频率/时钟关键数据的块，即使格式像图表标签
        # 这些块通常来自时钟树图或 PLL 配置图，有少量文字但数据很重要
        if re.search(r'\d{2,}\s*MHz', text) or re.search(r'\d+[-–]\d+\s*MHz', text):
            return False

        # 保护包含寄存器配置公式/步骤的块，即使后半部分是 ASCII 表格
        # 如 I2C_TRISE: "(1000 ns / 125 ns = 8 + 1)", "must be programmed with 09h"
        # 如 I2C_CCR: "CCR must be configured only when the I2C is disabled"
        # 这些块对回答寄存器配置问题至关重要
        if re.search(r'must be programmed with|must be configured only when|'
                     r'TRISE\[.*must be|CCR.*must be|'
                     r'ns / .*ns =|TPCLK1', text, re.IGNORECASE):
            return False

        # 保护 ADC 外部触发源选择表（EXTSEL/JEXTSEL 映射表）
        # 这些表将定时器触发信号映射到 EXTSEL 值，对配置定时器→ADC 链路至关重要
        # 表头如 "Table 69. External trigger for regular channels" 或表头行 "Source Type EXTSEL"
        if re.search(r'External trigger for (regular|injected) (channels|channel)|'
                     r'EXTSEL\[3:0\]|JEXTSEL\[3:0\]', text, re.IGNORECASE):
            return False

        lines = text.split('\n')
        total_lines = len(lines)
        natural_lines = 0  # 看起来像自然语言的行

        for line in lines:
            stripped = line.strip()
            if not stripped:
                continue

            # 中文行 → 自然语言
            if re.search(r'[一-鿿]', stripped):
                natural_lines += 1
                continue

            # 统计这一行的特征
            words = stripped.split()
            n_words = len(words)

            # 有多个单词且包含小写字母 → 像句子
            has_lowercase_word = any(
                re.search(r'[a-z]', w) for w in words
            )
            if n_words >= 3 and has_lowercase_word:
                natural_lines += 1
                continue

            # 单个长单词（>30字符）→ 可能是路径或标识符，不像表格
            if n_words == 1 and len(stripped) > 30:
                natural_lines += 1
                continue

            # "rw rw rw" 这种重复单 token → 不计数（是表格）
            # 纯数字行（"15 14 13 12..."） → 不计数（是表格）
            # 单个 token（"ARAMEN", "Reserved"）→ 不计数（是表格）

        # 如果自然语言行 < 总有效行的 30% → 噪音块
        effective_lines = total_lines if total_lines > 0 else 1
        ratio = natural_lines / effective_lines

        if ratio < 0.3:
            return True

        return False

    def _extract_register_context(self, text: str) -> str:
        """从噪声块中提取寄存器名等上下文信息。

        噪声块（ASCII 表格）虽然整体没法用，但表格头部通常有寄存器名，
        比如 "RCC AHB1 peripheral clock enable register (RCC_AHB1ENR)"。
        这些信息对理解相邻块的位描述至关重要——
        位描述只说 "Bit 5 GPIOFEN"，不提取寄存器名的话模型不知道它属于哪个寄存器。

        参数:
            text: 噪声块文本

        返回:
            提取到的上下文文本，没有则返回空字符串
        """
        parts = []
        for line in text.split('\n'):
            line = line.strip()
            if not line:
                continue
            # 匹配包含全大写标识符(>=4字符)的行，如 (RCC_AHB1ENR)
            if re.search(r'\([A-Z0-9_]{4,}\)', line):
                parts.append(line)
            # 匹配章节号 "7.3.10"
            elif re.match(r'^\d+\.\d+', line):
                parts.append(line)
        return ' | '.join(parts) if parts else ''

    def _build_register_hint(self, ctx: str) -> str:
        """根据寄存器上下文生成直白的总线提示。

        从寄存器名（如 RCC_AHB1ENR）解析出总线类型，
        生成足够直白的上下文，让保守的大模型也能得出正确结论。

        参数:
            ctx: _extract_register_context 返回的原始上下文

        返回:
            带明确总线结论的上下文字符串
        """
        match = re.search(r'\(([A-Z0-9_]{4,})\)', ctx)
        if not match:
            return ctx

        reg_name = match.group(1)

        # 从寄存器名中解析总线类型
        bus_map = {
            'AHB1': 'AHB1',
            'AHB2': 'AHB2',
            'AHB3': 'AHB3',
            'APB1': 'APB1',
            'APB2': 'APB2',
        }
        bus_type = None
        for key, desc in bus_map.items():
            if key in reg_name:
                bus_type = desc
                break

        # 把结论直接写在上下文里，不靠模型推断
        hint = f'{reg_name} 寄存器控制 {bus_type} 总线外设的时钟使能。'
        hint += f'因此以下描述的 GPIO 端口均挂载在 {bus_type} 总线上。'
        return hint

    def _inject_peripheral_knowledge(self, query: str) -> str:
        """自动从查询中提取外设名，注入对应的基地址/总线/时钟使能信息。

        替代之前碎片化的 GPIO 知识注入和 expand_query_for_bm25 中的手工规则。
        原理：匹配查询中的外设名（如 GPIOA、TIM2、SPI1），
        从 PERIPHERAL_KNOWLEDGE 字典查出关键信息，直接注入 prompt 上下文。

        参数:
            query: 用户原始查询

        返回:
            注入文本，没有匹配到外设则返回空字符串
        """
        found = set()
        # 用正则匹配外设名：GPIOA-K, TIM1-14, SPI1-3, USART1/2/3/6, UART4/5,
        # I2C1-3, ADC1-3, DAC, DMA1/2, CAN1/2, SDIO, DCMI, RNG, CRC, FSMC, SAI, SYSCFG, PWR, ETH
        # 注意：不能用 \b，因为中文不是 \w 字符，\b 只对 ASCII 生效
        for name in PERIPHERAL_KNOWLEDGE:
            if re.search(r'(?<![a-zA-Z0-9_])' + re.escape(name) + r'(?![a-zA-Z0-9_])',
                         query, re.IGNORECASE):
                found.add(name)

        if not found:
            return ""

        chip = _config.get("chip_info", {})
        ref_manual = chip.get("reference_manual", "RM0090")
        chip_name = chip.get("name", "STM32F407")
        lines = [f"\n[参考资料 0 — {ref_manual} 手册（{chip_name} 经验证的数据，优先级最高，如有冲突以此为准）]"]
        for name in sorted(found):
            info = PERIPHERAL_KNOWLEDGE[name]
            line = (f"{name}: 基地址 {info['base']}, "
                    f"挂载 {info['bus']} 总线, "
                    f"时钟使能 {info['clock_reg']} {info['clock_bit']}")
            lines.append(line)
        lines.append("以上信息请优先使用。\n")
        return "\n".join(lines)

    def _get_chunk_neighbors(self, bm25_idx: int, n: int = 1) -> list[tuple[str, dict]]:
        """获取某个 chunk 的前后相邻 chunk。

        为什么需要相邻块？PDF 里的寄存器描述通常跨多个 chunk：
        - chunk_N: 寄存器名 + 位表格
        - chunk_N+1: 位表格续
        - chunk_N+2: 位描述文字
        只拿 chunk_N 的话，大模型只能看到表格看不到说明。
        把前后块也带上，就完整了。

        参数:
            bm25_idx: BM25 索引（即 self._bm25_docs 的下标）
            n: 取前后各 n 个邻居

        返回:
            [(文本, 元数据), ...] 列表
        """
        neighbors = []
        total = len(self._bm25_docs)
        for offset in range(-n, n + 1):
            if offset == 0:
                continue  # 块自己已经在检索结果里了
            neighbor_idx = bm25_idx + offset
            if 0 <= neighbor_idx < total:
                neighbors.append((self._bm25_docs[neighbor_idx], self._bm25_metas[neighbor_idx]))
        return neighbors

    def generate(self, query: str) -> dict:
        """完整的 RAG 问答流程：
        1. 检索相关文本块
        2. 把检索结果和问题拼接成 Prompt
        3. 调用大模型生成答案
        4. 返回答案和参考信息

        参数:
            query: 用户输入的问题

        返回:
            字典：
            {
                "answer": "生成的回答",
                "references": [{"page": 256, "text": "...", "distance": 0.42}, ...],
                "retrieve_time": 检索耗时（秒）,
                "generate_time": 生成耗时（秒）,
            }
        """
        # ===== 第一步：检索 =====
        retrieve_start = time.time()
        try:
            documents, metadatas, scores = self.retrieve(query)
        except Exception as e:
            logger.error(f"检索失败：{e}", exc_info=True)
            return {
                "answer": f"检索模块出错：{e}",
                "references": [],
                "retrieve_time": time.time() - retrieve_start,
                "generate_time": 0,
            }
        retrieve_time = time.time() - retrieve_start

        if not documents:
            return {
                "answer": "抱歉，在 STM32F4 参考手册中没有找到与您问题相关的内容。请尝试换个方式提问。",
                "references": [],
                "retrieve_time": retrieve_time,
                "generate_time": 0,
            }

        # ===== 第二步：分离文本块和表格块 + 上下文组织 =====
        # 核心改进：不再丢弃 ASCII 表格块，而是标记后保留作为补充上下文。
        # 自然语言块排前面（模型优先参考），表格块排后面（有结构化数据）。
        text_chunks = []
        text_metas = []
        table_chunks = []
        table_metas = []
        table_pages = set()

        for doc, meta in zip(documents, metadatas):
            if self._is_noisy_chunk(doc):
                page = meta.get('page', 0)
                ctx = self._extract_register_context(doc)
                prefix = f"[表格数据 - 第{page}页]"
                if ctx:
                    prefix += f" [寄存器: {ctx}]"
                table_chunks.append(f"{prefix}\n{doc}")
                table_metas.append(meta)
                table_pages.add(page)
                logger.info(f"  标记表格块：第{page}页")
            else:
                text_chunks.append(doc)
                text_metas.append(meta)

        # 给靠近表格页的自然语言块注入寄存器上下文（帮助模型理解位描述）
        if table_pages:
            register_context = {}
            for i, (doc, meta) in enumerate(zip(self._bm25_docs, self._bm25_metas)):
                p = meta.get('page', 0)
                if p in table_pages:
                    ctx = self._extract_register_context(doc)
                    if ctx:
                        existing = register_context.get(p, '')
                        register_context[p] = (existing + ' | ' + ctx) if existing else ctx

            for i, (doc, meta) in enumerate(zip(text_chunks, text_metas)):
                page = meta.get('page', 0)
                for tp in table_pages:
                    if abs(page - tp) <= 1 and tp in register_context:
                        text_chunks[i] = f"[{self._build_register_hint(register_context[tp])}]\n\n{doc}"
                        break

        # 合并：自然语言在前（18条），表格在后（6条）
        all_docs = text_chunks + table_chunks
        all_metas = text_metas + table_metas

        # 去重
        seen = set()
        deduped_docs = []
        deduped_metas = []
        for doc, meta in zip(all_docs, all_metas):
            key = doc[:100]
            if key not in seen:
                seen.add(key)
                deduped_docs.append(doc)
                deduped_metas.append(meta)

        # 限长：自然语言 + 表格，防止 token 超限
        text_n = sum(1 for d in deduped_docs if not d.startswith("[表格数据"))
        table_n = len(deduped_docs) - text_n
        text_limit = 18
        table_limit = 6
        capped = []
        capped_metas = []
        t_cnt, tb_cnt = 0, 0
        for d, m in zip(deduped_docs, deduped_metas):
            if d.startswith("[表格数据"):
                if tb_cnt < table_limit:
                    capped.append(d)
                    capped_metas.append(m)
                    tb_cnt += 1
            else:
                if t_cnt < text_limit:
                    capped.append(d)
                    capped_metas.append(m)
                    t_cnt += 1
        deduped_docs = capped
        deduped_metas = capped_metas

        # ===== 第三步：拼接 Prompt =====
        context_parts = []
        for i, (doc, meta) in enumerate(zip(deduped_docs, deduped_metas), 1):
            page = meta.get("page", "未知")
            context_parts.append(f"[参考资料 {i} - 手册第 {page} 页]\n{doc}")

        context = "\n\n".join(context_parts)

        chip = _config.get("chip_info", {})
        chip_name = chip.get("name", "STM32F407")
        chip_family = chip.get("family", "STM32F405xx/07xx")
        max_sysclk = chip.get("max_sysclk_mhz", 168)

        # 构建完整的 Prompt
        system_prompt = (
            f"你是一个专业的 STM32 嵌入式开发助手。请根据以下参考资料回答用户问题。\n\n"
            "规则：\n"
            "1. 优先基于参考资料回答。如果资料提供了足够的信息（如寄存器名、位定义、公式），"
            "请直接引用并据此作答，不要因为资料表述形式（如表格、图表文字、分页分布）而拒绝回答。\n"
            "2. 如果资料给出了公式参数（如 CK_CNT = fCK_PSC / (PSC+1)），请直接当作公式使用。\n"
            "3. 如果资料给出了时钟频率和分频选项表，请根据数值关系推算配置值"
            "（如 AHB=168MHz 要得到 APB2=84MHz，查表得 PPRE2=100 二分频）。\n"
            "4. 如果参考资料确实不足以回答问题，请说'根据现有资料无法回答该问题'。\n"
            "5. 回答时请注明信息来源，如'(根据手册第X页)'。\n"
            "6. 回答要准确、简洁，用中文表述，控制在500字以内。\n"
            "7. 如果涉及寄存器和地址，必须逐字从参考资料中复制，不要推测或混淆不同外设的地址。\n"
            "8. 参考资料中标记为'[系统注入]'的数据已经过人工验证，优先于其他来源使用。\n"
            "9. 参考资料中标记为'[表格数据]'的块是手册原始表格，可供查阅但可能有解析不完整的情况。\n"
            "10. 对于模糊或过于宽泛的问题，先简要列出关键概念，再引导用户细化问题。\n\n"
            f"设备信息：\n"
            f"- 当前芯片：{chip_name}（{chip_family} 系列）\n"
            f"- 参考手册：{chip.get('reference_manual', 'RM0090')}\n"
            f"- 最高系统时钟：{max_sysclk} MHz\n"
            f"- 手册中凡提到 {chip_family}，其参数和规格同样适用于 {chip_name}"
        )

        # ===== 外设知识注入 =====
        # 自动从查询中提取外设名，注入基地址/总线/时钟使能等关键信息
        # 替换原来的只覆盖 GPIO 的硬编码注入
        peripheral_knowledge = self._inject_peripheral_knowledge(query)
        logger.info(f"  外设知识注入：{'有' if peripheral_knowledge else '无'}")

        user_prompt = (
            f"参考资料：\n\n{context}\n\n"
            f"用户问题：{query}\n\n"
            f"注意：{chip_name} 属于 {chip_family} 系列。"
            f"参考资料中凡提到 {chip_family} 的参数，"
            f"同样适用于 {chip_name}，请直接引用。\n\n"
            f"{peripheral_knowledge}"
            f"请根据上面的参考资料回答问题："
        )

        # ===== 第三步：调用大模型 =====
        generate_start = time.time()
        try:
            response = self.llm_client.chat.completions.create(
                model=LLM_MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.3,  # 低温度让回答更稳定、更准确
                max_tokens=2048,
            )
            answer = response.choices[0].message.content

            # DeepSeek Reasoner 有时把内容放在 reasoning_content 字段
            # content 可能为空，需要 fallback
            if not answer or not answer.strip():
                reasoning = getattr(response.choices[0].message, 'reasoning_content', None)
                if reasoning and reasoning.strip():
                    answer = reasoning.strip()
                    logger.info("使用 reasoning_content 作为回答（content 为空）")
                else:
                    answer = "（模型返回了空回答，请重试或换一种问法）"
                    logger.warning("大模型返回了空回答。")
        except Exception as e:
            logger.error(f"大模型调用失败：{e}", exc_info=True)
            answer = f"调用大模型时出错：{e}\n请检查 API_KEY 是否正确、网络是否畅通。"
        generate_time = time.time() - generate_start

        # ===== 第四步：组装结果 =====
        references = []
        # 用过滤后的结果（deduped_docs），未过滤的原始 scores 已经不再对应
        for doc, meta in zip(deduped_docs, deduped_metas):
            references.append({
                "page": meta.get("page", "未知"),
                "text": doc[:200] + "..." if len(doc) > 200 else doc,  # 截取前 200 字预览
                "score": 0,  # 过滤后得分无意义，填 0
            })

        logger.info(f"问答完成 | 检索：{retrieve_time:.2f}s | 生成：{generate_time:.2f}s")

        return {
            "answer": answer,
            "references": references,
            "retrieve_time": retrieve_time,
            "generate_time": generate_time,
        }

    @staticmethod
    def check_database_ready() -> bool:
        """检查 ChromaDB 是否已初始化且包含数据。

        返回:
            True 表示数据库可用
        """
        if not os.path.exists(CHROMA_DB_PATH):
            return False

        try:
            client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
            collections = client.list_collections()
            for col in collections:
                if col.name == COLLECTION_NAME and col.count() > 0:
                    return True
        except Exception:
            return False

        return False
