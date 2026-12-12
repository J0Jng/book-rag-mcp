# Book-RAG MCP

[![CI](https://github.com/J0Jng/book-rag-mcp/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/J0Jng/book-rag-mcp/actions/workflows/ci.yml)

把本地 EPUB、TXT 和 Markdown 书库变成可检索、可核对的知识源。用浏览器或 MCP 客户端搜索书籍，读取命中段落的上下文，点击引用回到原文章节并高亮对应文字。

[快速开始](#快速开始) · [接入 Agent](#接入-agent) · [原文阅读指南](docs/book-grounded-research.md) · [验收报告](docs/reports/book-grounded-research-acceptance.md)

## 快速开始

### 在 Windows 上体验样书

准备 Git 和 `uv`。下面的 PowerShell 命令使用 Python 3.12，并把仓库自带的样书放入新项目的书库。

```powershell
git clone https://github.com/J0Jng/book-rag-mcp.git
Set-Location book-rag-mcp
uv sync --python 3.12
New-Item -ItemType Directory -Force books/library | Out-Null
Copy-Item tests/fixtures/sample_book.md books/library/
uv run book-rag-mcp index
& ./scripts/start_reader.ps1
```

首次索引会下载本地 embedding 模型，首次检索会使用本地 reranker 模型。打开 [本地书库](http://127.0.0.1:8000)，搜索 `森林里的风声`，点击「定位并阅读上下文」。阅读页会打开《测试之书》的第二章并高亮命中的句子。选中文字后点击「复制引用」，即可取得所选原文与定位链接。按 `Ctrl+C` 停止阅读服务。

![Book-RAG 阅读器打开样书第二章并高亮检索命中的原文](docs/assets/reader-sample.png)

### 导入自己的书籍

默认书库为项目内的 `books/`。使用其他目录时，可先在 PowerShell 中设置 `$env:BOOK_RAG_LIBRARY = 'C:/path/to/books'`。将 Markdown 放进书库的 `library/`，或用下面的命令把 EPUB、TXT 批量转成 Markdown。将示例路径替换为待转换文件所在的目录。

```powershell
uv run book-rag-mcp convert --source 'C:/path/to/incoming-books' --copy-originals
uv run book-rag-mcp index
```

转换结果和原文件归档分别放在书库的 `library/` 和 `_originals/`。`--copy-originals` 会把原文件保留在导入目录。clone 得到的是程序和样书，本机书库和索引由使用者自行准备。

### 启动本地阅读与端口排查

在 Windows 上，也可以从任意目录用脚本的绝对路径启动。将下面的路径替换为实际项目路径。

```powershell
& 'C:\path\to\book-rag-mcp\scripts\start_reader.ps1'
```

在 macOS、Linux 或 WSL 中，从项目目录运行 `uv run book-rag-mcp web`。默认监听 `127.0.0.1:8000`。若 Windows 脚本提示端口占用，可运行 `Get-NetTCPConnection -LocalPort 8000 -State Listen | Select-Object LocalAddress, OwningProcess` 查看监听进程。确认是自己启动的旧服务后，可回到原窗口按 `Ctrl+C`。使用其他端口时，在项目目录运行现有 Web 命令。

```powershell
$env:BOOK_RAG_READER_BASE_URL = 'http://127.0.0.1:8001'
uv run book-rag-mcp web --host 127.0.0.1 --port 8001
```

同时在 Hermes 配置的 `mcp_servers.book-rag.env` 下加入 `BOOK_RAG_READER_BASE_URL: "http://127.0.0.1:8001"`，重启 Hermes 并重新检索即可生成对应端口的引用。阅读页打不开时，仍可通过 MCP 的 `get_passage` 取得原文和出处。传入检索结果的 `source`（对应 `book` 参数）、`position`、`book_hash` 和 `index_revision`。

## 核心能力

- **整理本地书库**。将 EPUB、TXT 转为带章节的 Markdown，增量更新索引。检索清理可跳过推荐序、版权页和致谢，`cleaning_report.json` 记录处理结果，阅读页保留归一后的全文。
- **混合检索与分书取材**。使用 `BAAI/bge-m3` 和 FAISS 做向量召回，结合 BM25 和 RRF（`k=60`），再由 `BAAI/bge-reranker-v2-m3` 精排。可按书籍、语言、workspace 和体裁缩小检索范围，并按书返回结果。
- **核对和引用原文**。查看完整目录，按章节精检索和续读。引用绑定源文件版本、索引修订和字符区间。点击链接可定位、高亮并复制当前选区的引用。
- **用摘要与概念寻找线索**。可按体裁离线补建章节摘要和概念，也可基于已有向量生成主题。引用前通过 `get_passage` 或章节阅读核对原文。
- **浏览器与 MCP 共用同一书库**。可在浏览器里检索和阅读，也可通过 stdio 或 HTTP/SSE 接入支持 MCP 的 Agent。

## 架构

```
        ┌─────────────┐
        │   AI Agent   │   (Claude Code / Codex / Cursor / ...)
        └──────┬──────┘
               │ MCP 协议 (stdio / HTTP-SSE)
        ┌──────┴──────┐
        │  MCP Layer   │  FastMCP 暴露工具
        └──────┬──────┘
        ┌──────┴──────┐
        │   RAG 内核   │  LangChain: 解析→切分→嵌入→检索
        └──────┬──────┘
        ┌──────┴──────┐
        │  书籍库目录  │  解析索引 (向量库)
        └─────────────┘
```

## 本地 Web 界面（无需 Agent）

不需要任何 Agent，直接在浏览器里操作：

```bash
uv run book-rag-mcp web   # 默认 http://127.0.0.1:8000，可用 --host / --port 调整
```

- 📚 **书籍库 / 批量转换**：列出库内书籍与索引状态，一键转换建索引，并展示新建 / 跳过 / 删除统计。
- 🔍 **数据搜索**：语义检索 query，支持 top_k、书名过滤与跨语言搜索，返回带相关度与原文片段的卡片。
- 📖 **已索引书籍**：查看每本书的语言、块数与最后更新时间。

Web 界面与 MCP 服务共享同一套 RAG 内核（解析 → 切分 → embedding → FAISS 索引），只是换了一个浏览器入口；前端为单文件（无外部依赖），由 Starlette 提供。

## 接入 Agent

把 Web 服务和 MCP 客户端指向同一个书库。以下配置使用 stdio，由客户端按需启动。需要 HTTP/SSE 时，在项目目录运行 `uv run book-rag-mcp --transport http`。

### Hermes (`~/.hermes/config.yaml`)

```yaml
mcp_servers:
  book-rag:
    command: "uv"
    args: ["--directory", "C:/path/to/book-rag-mcp", "run", "book-rag-mcp"]
    env:
      BOOK_RAG_LIBRARY: "C:/path/to/books"
```

### Claude Code (`.mcp.json`)

```json
{
  "mcpServers": {
    "book-rag": {
      "command": "uv",
      "args": ["--directory", "C:/path/to/book-rag-mcp", "run", "book-rag-mcp"],
      "env": { "BOOK_RAG_LIBRARY": "C:/path/to/books" }
    }
  }
}
```

Agent 负责提出研究问题、核对书中方法并结合外部事实进行分析。MCP 提供检索与原文读取，并在初始化时返回研究协议。Hermes 的常驻指令安装方法见 [研究与原文阅读指南](docs/book-grounded-research.md#启动与-hermes-接入)。

## 暴露的 MCP 工具

| 工具名 | 说明 |
|---|---|
| `list_indexed_books` | 列出已索引书籍及语言、块数 |
| `get_book_structure` | 返回书籍目录树（Markdown 缩进列表），先定位章节 |
| `search_within_section` | 在指定章节内精检索原文片段 |
| `get_passage` | 按 source、position、book_hash、index_revision 读取原文及相邻段落 |
| `get_section_content` | 读取章节原文快照，每次最多 15,000 字，按 offset 续取 |
| `search_book_knowledge` | 全局按内容检索，返回原文片段 + 相关度 + 来源 |
| `retrieve_concepts` | 仅知识类：检索框架/术语/心智模型条目（需离线概念索引，未建时返回提示） |
| `get_book_summaries` | 只读小说梗概或知识摘要及原文指针；按 section 过滤、offset 续取 |
| `search_by_topic` | 按主题名/描述或 topic-ID 返回分书原文成员；不代表跨书主题已对齐 |
| `refresh_book_index` | 增量同步书籍库索引 |

## 已知限制与不做的事

- **不支持 PDF**：只收能直接读取文字的格式（EPUB / TXT / Markdown）。PDF 尤其扫描版需要 OCR 与版面还原，属于独立问题域，见 `docs/ROADMAP.md`。
- **不生成回答**：Book-RAG 是无状态检索服务，循环思考与答案生成由接入 Agent 负责；可选离线摘要用于定位章节，引用前须核对原文。
- **引用定位包含章节 + position + 版本与字符区间，没有页码**：EPUB / TXT / MD 本身无稳定页码，能定位到章节与段落即可满足需求。
- **概念 / 摘要层需要 LLM**：未配置 `BOOK_RAG_LLM_API_KEY` 时索引照常构建，`retrieve_concepts` 返回「概念索引未构建」提示（不报错、不编造）。
- **单一书籍库**：一个 `BOOK_RAG_LIBRARY` 对应一个库，库内可配置多个 workspace；未声明的书显式归入 `_unclassified`。
- **分数语义**：检索结果含 `score_kind=rrf/rerank`；分数只用于排序，不是概率，不使用统一 0.5 阈值。
- **主题粒度**：当前单层 KMeans 产生宽主题或混合主题，仍可能包含署名等边缘短片段；名称/描述仅概括代表片段，不能推导全簇统一观点。真正的跨书主题对齐需要后续二次聚类，本期不做。

## 开发与验证

Windows 本地验收核对了 5 本书的 3,290 个索引片段，并在浏览器中验证了检索引用和选区链接。快速测试通过 312 项，真实模型效果测试通过 14 项。阅读服务关闭后，MCP 仍能读取原文。真实 Hermes 会话与待测场景详见 [研究与阅读验收报告](docs/reports/book-grounded-research-acceptance.md#2026-12-12-windows-本地收尾验收)。

```bash
uv sync --extra dev
uv run pytest              # 快速层：不下载模型
uv run pytest -m integration   # 效果层：真实 bge 模型的语义检索质量（模型未缓存自动 skip）
uv run ruff check src tests scripts

# S3 独立目录验收，输出真实证据；--build 可增量构建（禁用在线摘要）
uv run python scripts/verify_s3.py --index-dir books/.book_rag_index --output docs/reports/s3-evidence.json

# 显式补齐摘要，不重算正文向量；成功章节保存断点，失败返回非零
uv run book-rag-mcp summarize --book "杀死一只知更鸟"
uv run python scripts/verify_s4.py --build --regression

# 多书实际检索验证；显式离线主题构建和只读验证
uv run python scripts/verify_s5.py
uv run book-rag-mcp topics
uv run python scripts/verify_s6.py
```

摘要客户端读取 `BOOK_RAG_LLM_BASE_URL`、`BOOK_RAG_LLM_MODEL`、`BOOK_RAG_LLM_API_KEY`，
不自动读取其他应用的凭据文件。DeepSeek 官方接口可配置为 `https://api.deepseek.com` / `deepseek-flash`；
`BOOK_RAG_LLM_THINKING=disabled` 可关闭该提供方默认的推理模式，其他端点默认不发送此参数。
`BOOK_RAG_SUMMARY_WORKERS` 控制显式离线命令的并发（1–8，默认 4）。
小说用段落编号选择证据，再由代码映射回真实连续原文；人物名匹配只忽略排版空白，保存时恢复原文。
`summaries.pending.json` 保存断点，完整结果才发布到 `summaries.json`；
`summary_status.json` 记录完成数、书籍哈希和体裁，读取工具会拒绝过期或未完成的摘要。

多书 MCP 调用示例：`search_book_knowledge(query="风险与不确定性", books=["投资最重要的事", "诺贝尔经济学奖经典收藏版"], group_by_book=true)`。
`book` 与 `books` 互斥；空列表不会扩大为全库；`top_k` 至少等于语言/workspace/体裁过滤后的匹配书籍数。
Web `/api/search` 接受相同筛选参数，并在 `group_by_book=true` 时附加 `groups`，保留原有 `results`。

主题命令从本地 FAISS 读取全部向量并做 L2 归一化，比较候选 K 的余弦 silhouette 后选择最高者。
`topics.pending.json` 保存聚类/命名断点，完整结果发布到 `topics.json`；核心索引变动后拒绝旧主题。
`search_by_topic(query="风险", top_k=3, per_book=2)` 对主题名/描述做关键词匹配，或用 `topic-02` 等 ID 直取；
每个主题内按书返回距离中心最近的原文成员，不调用 LLM 或 embedding。

CI 见 `.github/workflows/ci.yml`（push / PR 跑 ruff + 快速层 pytest）。

缓存两份本地模型后，可设置 `HF_HUB_OFFLINE=1` 强制离线。可用 `BOOK_RAG_RERANK=0` 关闭精排。reranker 不可用时会记录原因并回退 RRF。CPU reranker 默认对 Linear 层使用动态 INT8，PyTorch 线程数为 `min(12, CPU 数)`。可设置 `BOOK_RAG_RERANK_INT8=0` 保留 FP32，或用 `BOOK_RAG_RERANK_CPU_THREADS` 调整进程共享的 PyTorch CPU 线程数。CUDA 保持原生精度。排序和延迟结果见 [S3 验收报告](docs/reports/s3-acceptance.md)。

库根可放 `jieba_dict.txt` 用户词典（如小说的实际译名），该文件不会作为书籍发现。
词典变更后刷新只重建 BM25，检索时也会按当前词典重建过期的内存 BM25。
章节原文保存在每书索引的 `sections.json`，与切分前正文一致；旧索引缺少快照时提示刷新。

## 项目结构

```
Book-RAG/
├── pyproject.toml          # 项目配置与依赖 [已就绪]
├── README.md               # 本文档 [已就绪]
├── IDEA.md                 # 项目灵感说明 [已就绪]
├── docs/plans/             # 实现任务书 [已就绪]
├── scripts/
│   └── inspect_library.py  # 书库结构体检（只读：章节/清洗/切分诊断）[已就绪]
├── src/book_rag/
│   ├── __init__.py         # 包声明 + 版本 [已就绪]
│   ├── cli.py              # 命令行入口 [已就绪]
│   ├── config.py           # 全局配置 [已就绪]
│   ├── convert/            # 书籍归一：EPUB/TXT → Markdown [已就绪]
│   │   ├── __init__.py
│   │   └── markdown.py     # 目录层级推断 + 正文提取 + 幂等落盘
│   ├── io/                 # 文档解析层 [已就绪]
│   │   ├── __init__.py
│   │   ├── loader.py       # 书籍发现、加载、hash [已就绪]
│   │   ├── parsers.py      # EPUB/TXT/MD 解析器 [已就绪]
│   │   ├── cleaning.py     # front/back matter 清洗层 [已就绪]
│   │   └── matter_titles.py# matter 标题词表 [已就绪]
│   ├── rag/                # RAG 内核 [已就绪]
│   │   ├── __init__.py
│   │   ├── embeddings.py   # embedding 模型缓存与路由 [已就绪]
│   │   ├── language.py     # 语言检测与模型选择 [已就绪]
│   │   ├── index.py        # FAISS 索引构建与增量同步 [已就绪]
│   │   ├── retriever.py    # 跨书检索 [已就绪]
│   │   ├── splitter.py     # 文本切分 [已就绪]
│   │   ├── structure.py    # TOC 目录树与章节匹配 [已就绪]
│   │   ├── llm.py          # 离线摘要用最小 LLM 客户端 [已就绪]
│   │   ├── summarizer.py   # 章节摘要抽取（可降级）[已就绪]
│   │   ├── summary_layer.py# 断点补建、完整发布与概念构建 [已就绪]
│   │   ├── topics.py       # 现有向量聚类、离线命名与主题原文检索 [已就绪]
│   │   └── concepts.py     # 概念索引构建与加载 [已就绪]
│   ├── servers/            # 服务适配层（MCP + Web）[已就绪]
│   │   ├── __init__.py
│   │   ├── mcp_server.py   # FastMCP 服务与工具定义 [已就绪]
│   │   └── web.py          # 本地 Web 服务（Starlette）[已就绪]
│   └── web/                # 前端静态页面 [已就绪]
│       └── index.html      # 单文件前端 [已就绪]
└── tests/                  # 单元测试（含 Web 端点测试）[已就绪]
```

## License

MIT
