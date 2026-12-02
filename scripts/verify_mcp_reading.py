"""Exercise the real stdio MCP transport without an external language model."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


def body(result):
    assert not getattr(result, "is_error", getattr(result, "isError", False)), result
    return "\n".join(c.text for c in result.content if c.type == "text")


async def main(require_derived_indexes: bool = False, output: Path | None = None):
    root = Path(__file__).resolve().parents[1]
    params = StdioServerParameters(
        command=sys.executable, args=["-m", "book_rag.cli"], cwd=str(root),
        env=dict(os.environ, BOOK_RAG_LIBRARY=str(root / "books"), HF_HUB_OFFLINE="1"),
    )
    report = {"transport": "stdio", "external_llm_used": False, "checks": []}
    async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
        initialization = await session.initialize()
        assert "Agent 推断" in initialization.instructions
        tools = await session.list_tools()
        report["tools"] = [tool.name for tool in tools.tools]
        assert len(report["tools"]) == 10 and "get_passage" in report["tools"]
        listing = body(await session.call_tool("list_indexed_books", {}))
        assert "斯坦福大学人生设计课" in listing
        source = "library/斯坦福大学人生设计课.md"
        structure = body(await session.call_tool("get_book_structure", {"book": source}))
        assert "section_id=" in structure and "未参与检索" in structure
        result = body(await session.call_tool("search_book_knowledge", {
            "query": "原型体验 探索职业方向", "book": source, "top_k": 3,
        }))
        version = re.search(r"book_hash: ([0-9a-f]{64})", result).group(1)
        revision = re.search(r"index_revision: ([0-9a-f]{64})", result).group(1)
        position = int(re.search(r"position: (\d+)", result).group(1))
        section_id = re.search(r"section_id: (s\d+)", result).group(1)
        passage = body(await session.call_tool("get_passage", {
            "book": source, "position": position, "book_hash": version, "index_revision": revision,
        }))
        assert "继续阅读原文" in passage and "原型" in passage
        content = body(await session.call_tool("get_section_content", {
            "book": source, "section_id": section_id, "book_hash": version, "limit": 100, "index_revision": revision,
        }))
        assert "offset=100" in content
        stale = body(await session.call_tool("get_passage", {
            "book": source, "position": position, "book_hash": "old", "index_revision": revision,
        }))
        assert "版本已变更" in stale
        stale_revision = body(await session.call_tool("get_passage", {
            "book": source, "position": position, "book_hash": version,
            "index_revision": "old",
        }))
        assert "索引修订已变更" in stale_revision
        books = [source, "library/投资最重要的事.md"]
        concepts = body(await session.call_tool("retrieve_concepts", {
            "query": "风险 原型", "books": books,
            "group_by_book": True, "top_k": 5,
        }))
        assert "定位线索" in concepts
        report["checks"] = ["instructions", "ten_tool_schemas", "book_listing", "full_structure",
                            "search_citation", "passage_original", "section_pagination",
                            "stale_version_rejected", "stale_revision_rejected"]
        groups = set(re.findall(r"(?m)^## (.+)$", concepts))
        assert all(book in groups or f"\n{book}：" in concepts for book in books)
        if groups == set(books):
            assert "覆盖缺口" not in concepts
            report["checks"].append("multibook_concept_groups")
        else:
            assert not require_derived_indexes and "可改用正文检索" in concepts
            report["checks"].append("multibook_concept_missing_fallback")
        if require_derived_indexes:
            summary = body(await session.call_tool("get_book_summaries", {"book": source, "limit": 1}))
            assert "离线 LLM 摘要用于定位章节" in summary and "position:" in summary
            topic = body(await session.call_tool("search_by_topic", {"query": "topic-00", "top_k": 1}))
            assert "以下成员片段才是书籍原文" in topic and "[阅读原文]" in topic
            report["checks"].extend(["offline_summary_pointers", "topic_original_citations"])
        report["sample"] = {"source": source, "book_hash": version, "position": position,
                            "section_id": section_id, "index_revision": revision}
    path = output or root / "docs/reports/reading-mcp-evidence.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-derived-indexes", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    asyncio.run(main(args.require_derived_indexes, args.output))
