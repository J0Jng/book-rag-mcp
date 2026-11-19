"""Audit every real chunk against its canonical original and exercise research retrieval."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from book_rag.config import BookRagConfig
from book_rag.rag import reading
from book_rag.rag.index import load_book_index, refresh_all_indexes
from book_rag.rag.retriever import _list_indexed_metas, search_books


def audit(config, queries=True):
    report = {"books": [], "queries": []}
    for meta in _list_indexed_metas(config.index_dir, config.library_path):
        payload = reading.read_book(config, meta.book_path)
        sections = {s["section_id"]: s for s in payload["sections"]}
        store, _ = load_book_index(config.index_dir, Path(meta.book_path))
        positions = {p["position"]: p for p in payload["passages"]}
        checked = 0
        for doc in store.docstore._dict.values():
            md = doc.metadata
            anchor = positions[md["position"]]
            assert all(anchor[k] == md[k] for k in ("section_id", "start_char", "end_char"))
            assert md["book_hash"] == payload["book_hash"]
            assert sections[md["section_id"]]["text"][md["start_char"]:md["end_char"]] == doc.page_content
            checked += 1
        assert checked == meta.chunk_count == len(positions)
        report["books"].append({"source": meta.book_path, "book_hash": meta.book_hash,
                                "index_revision": payload["index_revision"],
                                "chunks_verified": checked, "reading_sections": len(sections),
                                "excluded_readable_sections": sum(not s["indexed"]
                                                                  for s in sections.values())})
    if queries:
        for query in ("对现在的工作没有兴趣，如何探索职业方向和进行原型尝试", "研究公司估值时如何看待价格价值风险和不确定性"):
            results = search_books(query, config=config, top_k=5, search_all_languages=True)
            assert results
            hits = []
            for hit in results:
                item = reading.passage(config, hit.source, hit.position, hit.book_hash,
                                       index_revision=hit.index_revision)
                assert hit.content in item["text"] or item["truncated"]
                assert hit.index_revision == item["index_revision"]
                hits.append({"source": hit.source, "section": hit.section,
                             "position": hit.position, "score_kind": hit.score_kind,
                             "reader_url": item["reader_url"]})
            report["queries"].append({"query": query, "hits": hits})
    report["all_anchors_verified"] = True
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--no-queries", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("docs/reports/reading-evidence.json"))
    args = parser.parse_args()
    config = BookRagConfig.from_env()
    if args.build:
        result = refresh_all_indexes(config)
        print(f"rebuilt={len(result.built)} skipped={len(result.skipped)}", flush=True)
    report = audit(config, queries=not args.no_queries)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"verified {sum(b['chunks_verified'] for b in report['books'])} chunks; {args.output}")


if __name__ == "__main__":
    main()
