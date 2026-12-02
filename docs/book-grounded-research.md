# 用书中的知识研究现实问题

Book-RAG 提供方法发现、原文检索和阅读；接入 Agent 负责提问、联网和推理。
目标是让书籍实际影响研究路径，并让用户直接读到支撑分析的原文。

## 启动与 Hermes 接入

在项目目录运行：

```powershell
uv sync --extra dev
uv run book-rag-mcp index
uv run book-rag-mcp web
```

阅读服务默认位于 `http://127.0.0.1:8000`。需要改端口时，同时修改
`BOOK_RAG_READER_BASE_URL`，使 MCP 返回的链接与 Web 实际地址一致。
MCP stdio 进程由 Hermes 按需启动，阅读服务单独运行，不会由 MCP 隐式启动。

将接入配置合并到自己实际使用的 Hermes home（或 profile 子目录）：

```powershell
uv run python scripts/setup_hermes.py --home C:/Users/joeji/AppData/Local/hermes
```

脚本备份现有 `config.yaml` 与 `SOUL.md`，保留模型和其他设置，只更新 `book-rag` MCP
及有标记的研究协议块。重复执行会更新同一个块，不会叠加指令。随后新开 Hermes 会话。
Hermes 官方机制见 [MCP](https://hermes-agent.nousresearch.com/docs/user-guide/features/mcp/)
和 [上下文文件](https://hermes-agent.nousresearch.com/docs/user-guide/configuration#context-files-soulmd-agentsmd)。

Windows 原生接入使用 `uv` 的绝对路径及项目、书库的绝对路径。若 Hermes 在 WSL 中，
应使用 WSL 的 uv、`/mnt/f/code/projects/Book-RAG` 和可用的 Linux Python 环境；不要直接
复用 Windows 虚拟环境。阅读链接仍使用用户浏览器能访问的地址。

## Agent 如何工作

唯一研究协议位于 `src/book_rag/instructions.py` 的 `PLAYBOOK`。修改后重新运行接入脚本。
MCP 服务直接导入同一协议。

1. 相关的分析、决策与学习问题主动发现书籍；指定书籍时尊重用户范围。
2. 从任务寻找概念或原文，定位候选章节，再读取完整语义的原文与上下文。
3. 根据核实的方法明确需要了解的个人情况或现实事实，再追问或联网。
4. 关键分析旁展示原文与阅读链接，区分书中观点、外部事实及 Agent 推断。
5. 书库不足时说明覆盖缺口，允许标清来源继续分析；不虚构作者观点。

先给有依据的首轮分析，再通过对话深入。多书有不同观点时分别呈现，不为凑引用混用。
摘要、概念和主题只是导航；概念记录中的 position 是定位线索，不代表该条加工描述
已经得到对应段落逐项支持。必须回原文确认，必要时在该章重新精检索。

## 原文、定位和阅读

阅读原文来自归一后的完整文字，不代表原书排版、插图或页码。原始文件保留在归档中。
阅读快照在检索清理前生成，因此未参与检索的附文仍出现在阅读目录中。

检索结果保留 `source / section / position`，新增 `book_hash / index_revision / section_id /
start_char / end_char`。字符区间为章节正文内的 Unicode 半开区间，position 仍为全书
chunk 顺序号。`book_hash` 绑定源文件，`index_revision` 绑定源文件及切分/清理配置，
防止文件未变但重新切分后旧 position 指向其他段落。章节身份只保证在相同索引修订内有效。

新增 MCP 调用：

```text
get_passage(book=<source>, position=<position>, book_hash=<book_hash>, index_revision=<index_revision>)
get_section_content(book=<source>, section_id=<section_id>, book_hash=<book_hash>, index_revision=<index_revision>, offset=0)
```

`get_passage` 默认补前后各一段，可配置0–5段；单次上限15000字。超长内容按返回的
offset 续读。摘录直接来自原文连续切片，不从重叠 chunk 拼接重建。

引用相邻上下文时，使用 `get_passage` 返回的段落范围链接；不要沿用不覆盖引文的命中块链接，
也不要让模型自行推算字符偏移。回答中的原文使用引用块，保留原始文字与标点。

阅读页提供完整目录、原文高亮、前后章节、续读和复制引用。旧版本引用会被拒绝，
可选择浏览当前版本，但不会静默把旧指针套到新内容上。服务未启动时仍可在对话中读原文。

只读 HTTP 接口：

| 路径 | 参数 |
|---|---|
| `/api/books/structure` | `book`，可选 `book_hash / index_revision` |
| `/api/books/content` | `book`，`section_id` 或无歧义的 `section`，可选 `book_hash / index_revision / offset / limit` |
| `/read` | `book / book_hash / index_revision / section_id / start_char / end_char` |

## 旧书库迁移

旧转换可能已经丢弃附文，不能仅靠重建索引恢复。先使用本地 Git 中升级前的可信提交
核对旧生成结果，确认没有人工修改后恢复全文：

```powershell
uv run python scripts/migrate_fulltext.py --baseline-ref ccdd47931ebc426661410c129534455aa6426501
uv run python scripts/migrate_fulltext.py --baseline-ref ccdd47931ebc426661410c129534455aa6426501 --apply
uv run book-rag-mcp index
```

首条命令只生成预览。应用时备份原 Markdown 和转换记录，原始文件不移动、不修改。
缺少原始文件或输出与旧转换器不一致时保留现有文本并报告待处理项，不猜测恢复。
`--baseline-ref` 会加载该提交的本地转换器代码，因此只能使用自己信任的 Git 提交。

索引格式与构建配置变化会触发重建，新索引校验通过后原子发布，失败保留上一版。
结构迁移不自动批量调用 LLM。旧摘要、概念与主题会失效；需要时通过现有 `summarize`
和 `topics` 命令显式补建，正文检索和阅读无需这些派生索引。

## 验证

```powershell
uv run --extra dev pytest -q
uv run --extra dev ruff check src tests scripts
uv run python scripts/verify_reading.py
```

补建摘要、概念和主题后，可用真实 MCP stdio 验证跨书概念分组、章节摘要指针和主题原文链接。

```powershell
uv run python scripts/verify_mcp_reading.py --require-derived-indexes --output books/_acceptance/derived-mcp.json
```

真实书库审计检查全部 chunk 与原文切片、版本及 passage 映射的一致性，并执行人生设计
和公司研究方向的真实检索。该审计只能证明检索与定位，不替代真实 Hermes 会话验收。
完整验收还需核对两类回答的方法应用、外部来源、引用和阅读跳转，并覆盖无依据、观点冲突、
服务关闭和闲聊场景。证据与限制记录在 `docs/reports/`。

真实 Hermes 验收入口（会使用外部模型；只应在明确确认数据传输范围后运行）：

```powershell
uv run python scripts/verify_hermes.py --hermes C:/Users/joeji/AppData/Local/hermes/bin/hermes.cmd --home C:/Users/joeji/AppData/Local/hermes --case life --prepare-only
```

上述命令只在本地准备独立环境与传输范围。去掉 `--prepare-only` 才会实际运行；可选
`--case` 为 `life / company / missing / comparison / reader_off / casual`。
验收环境排除私人记忆、原身份设定与其他 MCP，使用独立工作目录；完整日志默认保存在
不入 Git 的 `books/_acceptance/`。脚本不会自动把模型返回认定为验收通过，仍须人工核对证据。
`reader_off` 验收需要在运行前后确认本地阅读端口无法建立连接，运行记录保留两次探测结果。

若明确要求直接使用本地默认 bot，可追加 `--default-bot`。此模式沿用所选 home 的模型、
工具及正常上下文，不建立独立 profile；同样需要在外部数据传输获授权后才能实际运行。

会话结束后，可执行引用审计：

```powershell
uv run python scripts/review_hermes.py books/_acceptance/default-bot/attempt-2/life.jsonl --hermes-home C:/Users/joeji/AppData/Local/hermes --output books/_acceptance/default-bot/attempt-2/life.review.json
```

审计核对逐字原文、实际工具输出和阅读链接覆盖范围；`--hermes-home` 只读取本次会话的
工具消息，补全 CLI 截断内容。语义正确性、方法适用条件及外部事实仍须单独复核。
