# AGENTS.md

## 项目定位
Book-RAG 是无状态书籍知识检索 MCP 服务。它帮助外层 Agent 运用书中知识分析现实问题，
同时向用户提供原文摘录、出处和可继续阅读的定位链接。

服务端只提供原子工具；问题拆解、联网取证、综合分析和生成由接入 Agent 执行。
支持 EPUB/TXT/Markdown，不支持 PDF/OCR。阅读以归一后的完整文本为准，不还原原版排版或页码。

## 编排纪律
研究协议的唯一代码真源为 [instructions.py](src/book_rag/instructions.py) 中的 `PLAYBOOK`。
MCP instructions 直接导入它，Hermes 接入脚本将同一内容合并到所选 profile。
修改研究行为时修改该协议，并同步接入配置，不另行复制一套冲突规则。

相关的分析、决策、学习问题主动查书。允许结合外部事实与 Agent 推理应用书中方法；
绝不编造书籍观点，禁止用外部知识补写或冒充书中内容。摘要与概念只帮助发现，引用必须核对原文。
关键分析旁呈现真实原文，区分书中观点、外部事实和 Agent 推断，明确书库覆盖缺口。

## 工具
- list_indexed_books：发现书籍、workspace、体裁与标签。
- get_book_structure：完整目录与 section_id，标注未参与检索的章节。
- search_book_knowledge：全库或指定书籍的原文检索，支持分书取材。
- search_within_section：章节内精检索。
- get_passage：通过 source、position、book_hash、index_revision 读取原文段落及相邻上下文。
- get_section_content：按章节读取原文，单次最多15000字，使用 offset 续读。
- retrieve_concepts：跨书发现概念与方法；加工条目不能当作原文引用。
- get_book_summaries：只读离线摘要，必须回到原文核对。
- search_by_topic：读取主题原文成员，不代表跨书观点对齐。
- refresh_book_index：增量同步与旧格式重建。

## 数据与验证纪律
- 阅读全文与检索清理分离，原始文件保留；不根据摘要恢复缺失原文。
- 定位绑定书籍版本、索引修订、原文章节身份及 Unicode 字符区间，不能用第一次字符串匹配猜位置。
- 索引发布前校验原文切片一致性；重建失败保留旧索引。
- pytest 快速层与 ruff 通过后，还须用真实书库与真实 Hermes 验收，不以模拟回答替代。
