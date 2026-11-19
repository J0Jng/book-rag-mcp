"""Versioned original-text reading. Never reconstruct text from overlapping chunks."""

from __future__ import annotations

import re
from itertools import pairwise
from pathlib import Path
from urllib.parse import urlencode

from book_rag.io.loader import compute_file_hash
from book_rag.rag.index import (
    _INDEX_IO_LOCK,
    citation_revision,
    get_book_index_dir,
    load_reading_snapshot,
)
from book_rag.rag.retriever import _list_indexed_metas, _matches_book

CONTENT_LIMIT = 15000


class ReadingError(ValueError):
    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


def read_book(config, book: str, book_hash: str | None = None,
              index_revision: str | None = None) -> dict:
    """Resolve only catalogued, library-contained books, then verify snapshot version."""
    with _INDEX_IO_LOCK:
        metas = _list_indexed_metas(config.index_dir, config.library_path)
        exact = [m for m in metas if m.book_path == book]
        matches = exact or [m for m in metas if _matches_book(m, book)]
        if not matches:
            raise ReadingError(f"未找到匹配的书籍：{book}", 404)
        if len(matches) != 1:
            raise ReadingError("书籍存在歧义，请使用完整 source：" +
                               "；".join(m.book_path for m in matches))
        meta = matches[0]
        source_path = (config.library_path / meta.book_path).resolve()
        if not source_path.is_relative_to(config.library_path.resolve()):
            raise ReadingError("拒绝读取书籍库之外的路径", 403)
        try:
            payload = load_reading_snapshot(get_book_index_dir(
                config.index_dir, Path(meta.book_path)))
        except ValueError as exc:
            raise ReadingError(str(exc), 409) from exc
        if (payload.get("version") != 1 or payload.get("source") != meta.book_path
                or payload.get("book_hash") != meta.book_hash):
            raise ReadingError("原文快照版本不一致，请刷新索引", 409)
        if not source_path.is_file() or compute_file_hash(source_path) != meta.book_hash:
            raise ReadingError("书籍文件已变更，请刷新索引后阅读", 409)
        if book_hash and book_hash != payload["book_hash"]:
            raise ReadingError("原文版本已变更；旧引用不能定位当前版本，请重新检索", 409)
        revision = citation_revision(meta.book_hash, meta.build_fingerprint)
        if index_revision and index_revision != revision:
            raise ReadingError("索引修订已变更；旧位置不能用于当前索引，请重新检索", 409)
        payload["index_revision"] = revision
        return payload


def reading_link(config, source: str, book_hash: str, section_id: str,
                 start_char: int = 0, end_char: int = 0, index_revision: str = "") -> str:
    return config.reader_base_url.rstrip("/") + "/read?" + urlencode({
        "book": source, "book_hash": book_hash, "section_id": section_id,
        "start_char": start_char, "end_char": end_char,
        "index_revision": index_revision,
    })


def structure(config, book: str, book_hash: str | None = None,
              index_revision: str | None = None) -> dict:
    payload = read_book(config, book, book_hash, index_revision)
    return {"source": payload["source"], "book_hash": payload["book_hash"],
            "index_revision": payload["index_revision"],
            "sections": [{k: v for k, v in s.items() if k != "text"}
                         for s in payload["sections"]]}


def select_section(payload: dict, section_id: str | None = None,
                   section: str | None = None) -> dict:
    from book_rag.rag.structure import matches_section

    if section_id:
        matches = [s for s in payload["sections"] if s["section_id"] == section_id]
    else:
        exact = [s for s in payload["sections"] if s["path"] == section]
        matches = exact or [s for s in payload["sections"]
                            if section and matches_section(s["path"], section)]
    if not matches:
        raise ReadingError("未找到章节，请先获取完整目录", 404)
    if len(matches) != 1:
        raise ReadingError("章节存在歧义，请使用 section_id：" + "；".join(
            f"{s['section_id']} {s['path']}" for s in matches))
    return matches[0]


def section_content(config, book: str, *, section_id: str | None = None,
                    section: str | None = None, book_hash: str | None = None,
                    offset: int = 0, limit: int = CONTENT_LIMIT,
                    index_revision: str | None = None) -> dict:
    payload = read_book(config, book, book_hash, index_revision)
    item = select_section(payload, section_id, section)
    offset, limit = max(0, int(offset)), max(1, min(CONTENT_LIMIT, int(limit)))
    total = len(item["text"])
    offset = min(offset, total)
    end = min(offset + limit, total)
    return {
        "source": payload["source"], "book_hash": payload["book_hash"],
        "index_revision": payload["index_revision"],
        "section_id": item["section_id"], "section": item["path"],
        "indexed": item["indexed"], "text": item["text"][offset:end],
        "start_char": offset, "end_char": end, "total_chars": total,
        "next_offset": end if end < total else None,
        "reader_url": reading_link(config, payload["source"], payload["book_hash"],
                                   item["section_id"], offset, end, payload["index_revision"]),
    }


def legacy_section_content(config, book: str, section: str, *, book_hash: str | None = None,
                           offset: int = 0, limit: int = CONTENT_LIMIT,
                           index_revision: str | None = None) -> str:
    """Keep explicit parent-section reads; reject ambiguous partial chapter names."""
    from book_rag.rag.structure import matches_section

    payload = read_book(config, book, book_hash, index_revision)
    matches = [s for s in payload["sections"] if matches_section(s["path"], section)]
    if len(matches) <= 1:
        return format_content(section_content(config, book, section=section, book_hash=book_hash,
                                               offset=offset, limit=limit,
                                               index_revision=payload["index_revision"]))
    nodes = set()
    for item in payload["sections"]:
        parts = item["path"].split(" > ")
        nodes.update(" > ".join(parts[:i]) for i in range(1, len(parts) + 1))
    exact = [n for n in nodes if n == section.strip()]
    roots = exact or [n for n in nodes if n.split(" > ")[-1] == section.strip()]
    if len(roots) != 1:
        # select_section supplies the useful candidate IDs in its error.
        select_section(payload, section=section)
        raise ReadingError("章节存在歧义，请使用 section_id")
    root = roots[0]
    matches = [s for s in payload["sections"]
               if s["path"] == root or s["path"].startswith(root + " > ")]
    if len(matches) > 1 and len({s["path"] for s in matches}) == 1:
        raise ReadingError("同名章节存在歧义，请使用 section_id：" +
                           "；".join(s["section_id"] for s in matches))
    text = "\n".join(s["text"] for s in matches)
    offset = max(0, int(offset))
    end = min(offset + max(1, min(CONTENT_LIMIT, int(limit))), len(text))
    if offset >= len(text):
        return f"### {payload['source']} · {root}\n\n已到达或超出本章末尾。"
    hint = (f"内容已截断，请保持 section={section}、offset={end} 续取。"
            if end < len(text) else "已返回本章末尾。")
    url = reading_link(config, payload["source"], payload["book_hash"], matches[0]["section_id"],
                       index_revision=payload["index_revision"])
    return (f"### {payload['source']} · {root}（按阅读顺序聚合 {len(matches)} 节）\n"
            f"book_hash: {payload['book_hash']} · index_revision: {payload['index_revision']} · "
            f"[打开首节与完整目录]({url})\n\n"
            + text[offset:end] + f"\n\n（{hint}）")


def passage(config, book: str, position: int, book_hash: str,
            context_paragraphs: int = 1, *, index_revision: str | None = None) -> dict:
    if not book_hash or not book_hash.strip():
        raise ReadingError("get_passage 必须提供检索结果中的 book_hash")
    payload = read_book(config, book, book_hash, index_revision)
    if not index_revision:
        raise ReadingError("请提供检索结果中的 index_revision；仅 book_hash 不能验证 chunk 位置")
    anchor = next((p for p in payload["passages"] if p["position"] == position), None)
    if anchor is None:
        raise ReadingError("未找到片段 position，请重新检索", 404)
    item = select_section(payload, anchor["section_id"])
    text = item["text"]
    # Paragraph ranges preserve all original whitespace; never join edited excerpts.
    boundaries = [0] + [m.end() for m in re.finditer(r"\n[ \t]*\n", text)] + [len(text)]
    first = next(i for i in range(len(boundaries) - 1)
                 if boundaries[i + 1] > anchor["start_char"])
    last = next(i for i in range(first, len(boundaries) - 1)
                if boundaries[i + 1] >= anchor["end_char"])
    context = max(0, min(5, int(context_paragraphs)))
    start = boundaries[max(0, first - context)]
    # Do not lose the hit when its leading paragraph exceeds the response limit.
    if anchor["end_char"] - start > CONTENT_LIMIT:
        start = max(start, min(anchor["start_char"], anchor["end_char"] - CONTENT_LIMIT))
    end = boundaries[min(len(boundaries) - 1, last + 1 + context)]
    result = section_content(config, book, section_id=item["section_id"],
                             book_hash=book_hash, offset=start, limit=end - start,
                             index_revision=payload["index_revision"])
    result.update(position=position, match_start=anchor["start_char"],
                  match_end=anchor["end_char"], truncated=result["end_char"] < end)
    result["reader_url"] = reading_link(config, payload["source"], book_hash,
                                         item["section_id"], anchor["start_char"],
                                         anchor["end_char"], payload["index_revision"])
    # A quote may come from the adjacent context rather than the search chunk.
    # Give the agent ready-made paragraph links; it must not count Unicode offsets.
    result["paragraphs"] = []
    for left, right in pairwise(boundaries):
        left, right = max(left, result["start_char"]), min(right, result["end_char"])
        while left < right and text[left].isspace():
            left += 1
        while right > left and text[right - 1].isspace():
            right -= 1
        if right <= left:
            continue
        result["paragraphs"].append({
            "start_char": left, "end_char": right, "preview": text[left:min(right, left + 32)],
            "reader_url": reading_link(config, payload["source"], book_hash,
                                       item["section_id"], left, right, payload["index_revision"]),
        })
    return result


def format_content(item: dict) -> str:
    if item["start_char"] >= item["total_chars"]:
        return f"### {item['source']} · {item['section']}\n\n已到达或超出本章末尾。"
    continuation = (
        f"\n\n（内容已截断：单次上限 15000 字；请用 section_id={item['section_id']}、"
        f"offset={item['next_offset']} 续取。）"
        if item["next_offset"] is not None else "\n\n（已返回本章末尾。）"
    )
    return (f"### {item['source']} · {item['section']}\n"
            f"book_hash: {item['book_hash']} · index_revision: {item['index_revision']} · "
            f"section_id: {item['section_id']} · "
            f"字符区间 [{item['start_char']}, {item['end_char']}) / {item['total_chars']} · "
            f"[继续阅读原文]({item['reader_url']})\n\n{item['text']}" + continuation)
