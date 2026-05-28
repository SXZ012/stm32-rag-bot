"""
Streamlit Web 界面
==================
提供聊天风格的问答界面，用户可以用中文自然语言提问 STM32 相关问题。
启动方式：streamlit run app.py
"""

import os
import sys
import time
import logging

import streamlit as st

# 导入本项目的 RAG 引擎
from rag_engine import RAGEngine

# ==================== 日志配置 ====================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ==================== 页面基础配置 ====================
# 这些必须是 Streamlit 最先调用的命令
st.set_page_config(
    page_title="STM32 手册智能问答机器人",
    page_icon="🔧",
    layout="wide",
)

# ==================== 侧边栏 ====================
with st.sidebar:
    st.title("🔧 STM32 手册问答机器人")
    st.markdown("---")

    st.subheader("📖 使用说明")
    st.markdown("""
    1. 在下方输入框中用**中文**输入问题
    2. 系统会从 STM32F4 参考手册中查找相关内容
    3. AI 会结合手册内容生成答案，并注明出处
    """)

    st.markdown("---")
    st.subheader("💡 示例问题")
    st.markdown("""
    - GPIO 寄存器有哪些？怎么配置？
    - 系统时钟最大能到多少 MHz？
    - 如何配置串口 USART1？
    - NVIC 中断优先级怎么设置？
    - SPI 通信的时钟极性和相位是什么意思？
    """)

    st.markdown("---")
    st.subheader("⚙️ 配置信息")
    st.markdown(f"- 嵌入模型：paraphrase-multilingual-MiniLM-L12-v2")
    st.markdown(f"- 大模型：DeepSeek-Chat")
    st.markdown(f"- 向量数据库：ChromaDB")
    st.markdown(f"- 检索数量：Top 3")

    # API Key 状态提示
    api_key = os.environ.get("API_KEY", "")
    if api_key:
        st.success("✅ API Key 已配置")
    else:
        st.error("❌ 未设置 API_KEY 环境变量")

    st.markdown("---")

    # 清空对话按钮
    if st.button("🗑️ 清空对话历史", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.caption("Made with ❤️ using Streamlit + LangChain + ChromaDB")


# ==================== 初始化检查 ====================
def init_engine():
    """延迟初始化 RAG 引擎（只初始化一次，缓存到 session_state）。

    为什么要延迟？
    - 首次加载页面时不需要问答功能（用户还没输入）
    - 等用户真正提问时才加载模型，节省启动时间
    """
    if "rag_engine" not in st.session_state:
        with st.spinner("🔄 正在加载模型...（首次加载约需 10-30 秒）"):
            try:
                st.session_state.rag_engine = RAGEngine()
                logger.info("RAG 引擎初始化成功。")
            except Exception as e:
                st.error(f"❌ RAG 引擎初始化失败：{e}")
                logger.error(f"RAG 引擎初始化失败：{e}", exc_info=True)
                st.stop()


def check_database():
    """检查 ChromaDB 是否已初始化。"""
    if not RAGEngine.check_database_ready():
        st.error("""
        ⚠️ **ChromaDB 尚未初始化！**

        请先运行预处理脚本，将 PDF 转换为向量数据库：

        ```bash
        python preprocess.py
        ```

        这个脚本会：
        1. 读取 `stm32f4_manual.pdf`
        2. 将文本分成小块
        3. 用 AI 模型生成向量
        4. 存入 ChromaDB 数据库

        处理完成后，刷新本页面即可开始问答。
        """)
        return False
    return True


# ==================== 会话状态初始化 ====================
if "messages" not in st.session_state:
    st.session_state.messages = []
if "engine_initialized" not in st.session_state:
    st.session_state.engine_initialized = False

# ==================== 主界面 ====================

# 标题
st.title("🔧 STM32 手册智能问答机器人")
st.caption("基于 RAG 技术，从 STM32F4 参考手册中检索答案 — 支持中文自然语言提问")

# 先检查数据库
if not check_database():
    st.stop()

# 显示历史消息（聊天风格）
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

        # 如果是 AI 回答，显示参考来源和耗时
        if msg["role"] == "assistant" and "references" in msg:
            with st.expander("📚 查看参考来源"):
                # 显示耗时
                retrieve_time = msg.get("retrieve_time", 0)
                generate_time = msg.get("generate_time", 0)
                st.caption(f"🔍 检索耗时：{retrieve_time:.2f}s | 🤖 生成耗时：{generate_time:.2f}s | ⏱️ 总耗时：{retrieve_time + generate_time:.2f}s")

                st.markdown("---")
                for i, ref in enumerate(msg["references"], 1):
                    page = ref["page"]
                    score = ref["score"]
                    text = ref["text"]
                    # RRF 得分，越大越相关
                    relevance = "⭐⭐⭐" if score > 0.03 else "⭐⭐" if score > 0.015 else "⭐"
                    st.markdown(f"**来源 {i}：手册第 {page} 页**（相似度：{relevance}）")
                    st.markdown(f"> {text}")
                    if i < len(msg["references"]):
                        st.markdown("---")

# ==================== 用户输入区域 ====================

# 放在页面底部，聊天风格输入框
if prompt := st.chat_input("请输入您关于 STM32 的问题..."):
    # 1. 显示用户消息
    st.chat_message("user").markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    # 2. 初始化引擎（如果还没初始化）
    init_engine()

    # 3. 调用 RAG 引擎生成回答
    with st.chat_message("assistant"):
        with st.spinner("🤔 正在检索相关资料并生成回答..."):
            try:
                result = st.session_state.rag_engine.generate(prompt)
                answer = result["answer"]
                retrieve_time = result["retrieve_time"]
                generate_time = result["generate_time"]
                references = result["references"]
            except Exception as e:
                answer = f"❌ 出错了：{e}"
                retrieve_time = 0
                generate_time = 0
                references = []
                logger.error(f"生成回答时出错：{e}", exc_info=True)

        # 显示回答
        st.markdown(answer)

        # 显示参考来源（折叠区域）
        if references:
            with st.expander("📚 查看参考来源"):
                # 耗时
                st.caption(
                    f"🔍 检索耗时：{retrieve_time:.2f}s | "
                    f"🤖 生成耗时：{generate_time:.2f}s | "
                    f"⏱️ 总耗时：{retrieve_time + generate_time:.2f}s"
                )
                st.markdown("---")

                for i, ref in enumerate(references, 1):
                    page = ref["page"]
                    score = ref["score"]
                    text = ref["text"]
                    # RRF 得分，越大越相关
                    if score > 0.03:
                        relevance = "⭐⭐⭐ 高度相关"
                    elif score > 0.015:
                        relevance = "⭐⭐ 中度相关"
                    else:
                        relevance = "⭐ 一般相关"

                    st.markdown(f"**来源 {i}：手册第 {page} 页**（{relevance}）")
                    st.markdown(f"> {text}")

                    if i < len(references):
                        st.markdown("---")
        else:
            st.caption("未找到相关参考资料。")

    # 4. 将 AI 回答存入历史
    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "references": references,
        "retrieve_time": retrieve_time,
        "generate_time": generate_time,
    })
