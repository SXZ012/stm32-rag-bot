# STM32 手册智能问答机器人

基于 RAG（检索增强生成）技术的 STM32 参考手册智能问答系统。输入中文自然语言问题，系统从手册中检索相关内容，结合 DeepSeek Reasoner 大模型生成带出处的准确答案。

**换芯片/换手册时，只需修改 `config.yaml`，无需改代码。**

## 功能列表

- 中文自然语言提问，支持中英混合、极短/极长、多问题合并等各种边界查询
- **混合检索**：向量语义检索 + BM25 关键词检索 → RRF 融合 → 余弦相似度重排序
- **外设知识库自动注入**：从 `config.yaml` 读取外设基地址/总线/时钟使能信息，自动注入 prompt，防止模型读错内存映射表
- **表格数据保留**：ASCII 寄存器表格不再丢弃，标记后作为补充上下文
- 每条回答标注手册页码，可展开查看原文
- 聊天式多轮对话界面，带历史记录
- 显示检索和生成耗时
- 芯片切换只需修改 `config.yaml`，代码完全通用
- Docker 一键部署

## 技术栈

| 层级 | 技术 | 作用 |
|------|------|------|
| 界面 | Streamlit | Web 聊天界面 |
| PDF 解析 | PyMuPDF (fitz) | 提取 PDF 文本 |
| 文本分块 | LangChain RecursiveCharacterTextSplitter | 智能切片 |
| 向量嵌入 | sentence-transformers (paraphrase-multilingual-MiniLM-L12-v2) | 文本→向量 |
| 向量数据库 | ChromaDB | 存储和检索向量 |
| 关键词检索 | BM25 (rank_bm25) | 精确匹配技术术语，补向量检索短板 |
| 融合排序 | RRF (Reciprocal Rank Fusion) + 余弦重排 | 双路检索结果融合 |
| 大模型 | DeepSeek Reasoner (OpenAI 兼容接口) | 推理 + 生成回答 |
| 配置驱动 | YAML | 芯片/外设/术语映射统一管理 |
| 部署 | Docker | 容器化 |

## 项目结构

```
stm32-rag-bot/
├── config.yaml            # 芯片配置文件（换芯片只改这里）
├── preprocess.py          # 预处理：PDF → 分块 → 向量 → ChromaDB
├── rag_engine.py          # RAG 核心引擎：混合检索 + 外设注入 + 生成
├── app.py                 # Streamlit Web 界面
├── requirements.txt       # Python 依赖
├── Dockerfile             # Docker 构建文件
├── .dockerignore          # Docker 忽略文件
├── .gitignore             # Git 忽略文件
├── .env.example           # 环境变量模板
├── test_edge_cases.py     # 边界测试（短查询/混合/否定/闲聊等 23 项）
├── test_generalization.py # 泛化能力测试（冷门外设/表格/复合/跨章 20 项）
├── test_deep.py           # 深度测试（DMA/NVIC/看门狗/陷阱等 21 项）
└── README.md              # 本文件
```

## 本地运行步骤

### 1. 安装 Python 依赖

```bash
# 创建虚拟环境（推荐）
python3.11 -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 安装依赖
pip install -r requirements.txt
```

### 2. 设置 API Key

```bash
# 设置 DeepSeek API Key
# 获取地址：https://platform.deepseek.com/api_keys
export API_KEY="你的DeepSeek_API_Key"
```

### 3. 预处理 PDF

```bash
python preprocess.py
```

这个脚本会：
- 读取 `stm32f4_manual.pdf` 的每一页文本
- 将文本切成 500 字的小块（相邻块重叠 50 字）
- 用嵌入模型将文本块变成向量
- 存入 ChromaDB（保存在 `./chroma_db` 目录）

### 4. 启动 Web 应用

```bash
streamlit run app.py
```

浏览器访问 http://localhost:8501 即可使用。

## Docker 部署步骤

### 1. 构建镜像

```bash
docker build -t stm32-rag-bot .
```

### 2. 运行容器

```bash
# 预处理 PDF（生成 chroma_db）
docker run --rm \
  -v $(pwd)/chroma_db:/app/chroma_db \
  -e API_KEY="你的DeepSeek_API_Key" \
  stm32-rag-bot \
  python preprocess.py

# 启动 Web 服务
docker run -d \
  --name stm32-rag \
  -p 8501:8501 \
  -v $(pwd)/chroma_db:/app/chroma_db \
  -e API_KEY="你的DeepSeek_API_Key" \
  stm32-rag-bot
```

浏览器访问 http://localhost:8501 即可使用。

## 使用示例

在聊天框输入以下问题试试：

- "GPIOA的基地址是什么，挂载在哪个总线"
- "GPIOF的clock enable在哪个register的第几位"
- "系统时钟最高能到多少 MHz？PLL 怎么配置？"
- "USART1和USART6的时钟源一样吗"
- "TIM2和TIM5的计数器位宽有什么区别"
- "SPI1使用DMA2发送大量数据时，DMA传输完成中断和SPI的TXE中断在触发时序上有什么区别"

## 切换到其他芯片

只需修改 `config.yaml` 中的四个部分：

| 配置项 | 说明 | 示例（STM32F103） |
|--------|------|-------------------|
| `chip_info` | 芯片型号、家族、参考手册 | name: STM32F103, family: STM32F103xx |
| `peripherals` | 外设基地址、总线、时钟使能 | 根据新手册的内存映射表修改 |
| `term_mapping` | 中文术语→英文映射 | 通常不需改动 |
| `module_expansions` | BM25 模块检索关键词 | 按新手册的章节特点调整 |

修改完后重新运行 `python preprocess.py`（使用新手册 PDF）即可。

## 常见问题 FAQ

**Q: 首次运行 preprocess.py 时很慢？**
A: 首次运行需要从 HuggingFace 下载嵌入模型（约 470MB），之后会缓存到本地。

**Q: 提示找不到 PDF 文件？**
A: 请确保参考手册 PDF 文件在当前目录下。默认名称为 `stm32f4_manual.pdf`，可在 `preprocess.py` 中修改 `PDF_PATH`。

**Q: API 调用失败？**
A: 请检查：
1. `API_KEY` 环境变量是否正确设置
2. DeepSeek API 账户余额是否充足
3. 网络是否能访问 `api.deepseek.com`

**Q: 回答不准确怎么办？**
A: 可以尝试：
1. 检查 `config.yaml` 中外设基地址/时钟信息是否正确
2. 调整 `rag_engine.py` 中 `retrieve()` 的 `top_k` 检索数量
3. 查看是否是冷门外设（手册中没有详细寄存器描述），模型会诚实拒绝

## 后续优化方向

- ~~支持混合检索（关键词 + 向量），提高召回率~~ ✅ 已完成
- ~~支持 Rerank 重排序，让最相关的内容排在前面~~ ✅ 已完成（余弦相似度重排）
- ~~芯片配置外部化，切换芯片只改配置文件~~ ✅ 已完成（config.yaml）
- 加入用户反馈机制（点赞/点踩）
- 支持多文档检索（同时查询多本手册）
- 复杂问题自动拆分（多跳推理）
- 支持本地模型（Ollama）替代云端 API
