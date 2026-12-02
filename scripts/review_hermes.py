"""Audit real Hermes quotations against canonical text, retrieved material and reading links.

This checks evidence fidelity, not the semantic correctness of the agent's analysis.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from book_rag.config import BookRagConfig
from book_rag.rag import reading
from book_rag.rag.retriever import _list_indexed_metas


def unwrap(value):
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except ValueError:
            return value
        return unwrap(parsed)
    if isinstance(value, dict):
        for key in ("result", "text", "content"):
            if key in value:
                return unwrap(value[key])
    if isinstance(value, list):
        return "\n".join(unwrap(v) for v in value)
    return str(value)


def quotations(text):
    blocks = list(re.finditer(r"(?m)^(?:[ \t]*>[^\n]*(?:\n|$))+", text))
    if blocks:
        return [(m.start(), re.sub(r"(?m)^[ \t]*> ?", "", m.group()).strip()) for m in blocks]
    # The baseline default bot used outer typographic quotes instead of Markdown blocks.
    return [(m.start(), m.group(1).strip()) for m in re.finditer(
        r"原文：\n(.*?)\n\n【Agent 推断】", text, re.DOTALL
    )]


def review(trace: Path, config, hermes_home: Path | None = None) -> dict:
    rows = []
    for line in trace.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    finals = [row for row in rows if row.get("type") == "result"]
    if not finals:
        raise ValueError("会话没有终态 result 事件，不能认定完成")
    final = finals[-1]
    text = final.get("text", "")
    trace.with_suffix(".answer.md").write_text(text, encoding="utf-8")
    tool_uses = [row for row in rows if row.get("type") == "tool_use"]
    tool_results = [row for row in rows if row.get("type") == "tool_result"]
    corpus = [reading.read_book(config, m.book_path) for m in
              _list_indexed_metas(config.index_dir, config.library_path)]
    material = "\n\n".join(unwrap(row.get("output", "")) for row in tool_results
                           if str(row.get("name", "")).startswith("mcp__book_rag__"))
    messages = []
    if hermes_home:
        # CLI stream events may clip a long result. The exact test session's stored
        # tool messages supply the original payload; no system or memory rows are read.
        database = (hermes_home / "state.db").resolve().as_uri() + "?mode=ro"
        with sqlite3.connect(database, uri=True) as connection:
            if connection.execute("SELECT 1 FROM sessions WHERE id=?",
                                  (final["session_id"],)).fetchone() is None:
                raise ValueError("Hermes 数据库中找不到指定测试会话")
            messages = [dict(zip(("id", "name", "content", "call_id"), row, strict=True))
                        for row in connection.execute(
                            "SELECT id,tool_name,content,tool_call_id FROM messages "
                            "WHERE session_id=? AND role='tool' ORDER BY id", (final["session_id"],)
                        )]
        if (tool_uses or tool_results) and not messages:
            raise ValueError("会话日志有工具活动，但指定测试会话没有已存储工具消息")
        trace.with_suffix(".tools.json").write_text(json.dumps(messages, ensure_ascii=False, indent=2),
                                                   encoding="utf-8")
        material = "\n\n".join(unwrap(message["content"]) for message in messages
                               if str(message["name"]).startswith("mcp__book_rag__"))
    links = [(m.start(), m.group().rstrip("。；，")) for m in
             re.finditer(r"http://127\.0\.0\.1:\d+/read\?[^\s<>\])]+", text)]
    checked = []
    for number, (offset, raw) in enumerate(quotations(text), 1):
        candidates = [raw]
        if raw.startswith("“") and raw.endswith("”"):
            candidates.append(raw[1:-1])
        matches = []
        for quote in candidates:
            for book in corpus:
                for section in book["sections"]:
                    start = section["text"].find(quote)
                    if start >= 0:
                        matches.append((quote, book, section, start, start + len(quote)))
            if matches:
                break
        row = {"quote": number, "characters": len(candidates[-1]),
               "sha256": hashlib.sha256(candidates[-1].encode()).hexdigest(),
               "exact_original": bool(matches), "present_in_tool_output": False,
               "reading_link_covers_quote": False, "link_provided_by_tool": False}
        if matches:
            quote, book, section, start, end = matches[0]
            row.update(source=book["source"], section_id=section["section_id"],
                       section=section["path"], start_char=start, end_char=end,
                       characters=len(quote), sha256=hashlib.sha256(quote.encode()).hexdigest(),
                       present_in_tool_output=quote in material)
            for link_offset, url in links:
                if link_offset < offset:
                    continue
                params = {key: values[0] for key, values in parse_qs(urlsplit(url).query).items()}
                if (params.get("book") == book["source"]
                        and params.get("book_hash") == book["book_hash"]
                        and params.get("index_revision") == book["index_revision"]
                        and params.get("section_id") == section["section_id"]):
                    try:
                        covers = int(params["start_char"]) <= start and int(params["end_char"]) >= end
                    except (KeyError, ValueError):
                        covers = False
                    if covers:
                        row.update(reading_link_covers_quote=True, reader_url=url,
                                   link_provided_by_tool=url in material)
                        break
        checked.append(row)
    tools = [{"name": row.get("name"), "input": row.get("input")} for row in tool_uses]
    book_rag_used = any(str(row.get("name", "")).startswith("mcp__book_rag__")
                        for row in (*tool_uses, *tool_results, *messages))
    return {"trace": str(trace), "session_id": final.get("session_id"),
            "model_exit_code": final.get("exit_code"), "tool_calls": tools,
            "stored_tool_messages": len(messages), "book_rag_used": book_rag_used,
            "tool_errors": [{"name": row.get("name"), "output": unwrap(row.get("output"))[:500]}
                            for row in rows if row.get("type") == "tool_result" and row.get("is_error")],
            "quotes": checked, "all_quotes_verified": bool(checked) and all(
                q["exact_original"] and q["present_in_tool_output"] and q["reading_link_covers_quote"]
                and q["link_provided_by_tool"]
                for q in checked), "semantic_review_required": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--hermes-home", type=Path,
                        help="仅从指定 home 的本次 session_id 读取完整工具消息，避免流式日志截断")
    args = parser.parse_args()
    report = review(args.trace, BookRagConfig.from_env(), args.hermes_home)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"session": report["session_id"], "quotes": report["quotes"],
                      "all_quotes_verified": report["all_quotes_verified"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
