"""Original-text invariants across indexing, MCP, and the reading API."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
from starlette.testclient import TestClient
from test_index import FakeHashEmbeddings

from book_rag.config import BookRagConfig
from book_rag.rag import index, reading
from book_rag.rag.index import build_book_index, get_book_index_dir, refresh_all_indexes
from book_rag.servers import mcp_server
from book_rag.servers.web import create_web_app


@pytest.fixture
def library(tmp_path, monkeypatch):
    monkeypatch.setattr(index, "get_embeddings_for_language", lambda _: FakeHashEmbeddings())
    monkeypatch.setattr(index, "get_embeddings", lambda _: FakeHashEmbeddings())
    monkeypatch.setattr(index, "detect_language", lambda _: "zh")
    book = tmp_path / "book.md"
    book.write_text("# 推荐序\n附文必须保留。\n\n# 正文\n"
                    + ("相同段落😀，含有重复句子。\n\n" * 40)
                    + "# 正文\n另一个同名章节。\n\n# 致谢\n谢谢大家。", encoding="utf-8")
    cfg = BookRagConfig(tmp_path, tmp_path / ".index", chunk_size=65, chunk_overlap=20,
                        rerank_enabled=False)
    refresh_all_indexes(cfg)
    return cfg


def test_fulltext_and_every_chunk_anchor(library):
    payload = reading.read_book(library, "book.md")
    assert payload["sections"][0]["text"] == "附文必须保留。"
    assert not payload["sections"][0]["indexed"]
    assert "谢谢大家" in payload["sections"][-1]["text"]
    assert not payload["sections"][-1]["indexed"]
    store, _ = index.load_book_index(library.index_dir, Path("book.md"))
    sections = {s["section_id"]: s for s in payload["sections"]}
    starts = []
    for doc in store.docstore._dict.values():
        md = doc.metadata
        original = sections[md["section_id"]]["text"]
        assert original[md["start_char"]:md["end_char"]] == doc.page_content
        assert md["book_hash"] == payload["book_hash"]
        assert "附文必须保留" not in doc.page_content
        if md["section_id"] == "s1":
            starts.append(md["start_char"])
    assert len(starts) == len(set(starts)) > 2  # repeated text must not map to its first occurrence


def test_passage_is_contiguous_original_and_versioned(library):
    payload = reading.read_book(library, "book.md")
    anchor = payload["passages"][2]
    out = reading.passage(library, "book.md", anchor["position"], payload["book_hash"],
                          index_revision=payload["index_revision"])
    original = reading.select_section(payload, anchor["section_id"])["text"]
    assert out["text"] == original[out["start_char"]:out["end_char"]]
    assert out["start_char"] <= anchor["start_char"] < out["end_char"]
    assert "book_hash=" in out["reader_url"]
    for para in out["paragraphs"]:
        assert original[para["start_char"]:para["end_char"]].startswith(para["preview"])
        assert f"start_char={para['start_char']}" in para["reader_url"]
        assert f"end_char={para['end_char']}" in para["reader_url"]
    with pytest.raises(reading.ReadingError, match="版本已变更"):
        reading.passage(library, "book.md", 0, "old-version")
    assert "position:" in mcp_server.get_passage("book.md", 0, payload["book_hash"], config=library,
                                                   index_revision=payload["index_revision"])


def test_duplicate_section_names_require_id(library):
    with pytest.raises(reading.ReadingError, match="歧义"):
        reading.section_content(library, "book.md", section="正文")
    assert reading.section_content(library, "book.md", section_id="s2")["text"] == "另一个同名章节。"


def test_unicode_pages_reconstruct_full_original(library):
    payload = reading.read_book(library, "book.md")
    original = reading.select_section(payload, "s1")["text"]
    parts, offset = [], 0
    while True:
        page = reading.section_content(library, "book.md", section_id="s1", offset=offset, limit=19)
        parts.append(page["text"])
        if page["next_offset"] is None:
            break
        offset = page["next_offset"]
    assert "".join(parts) == original


def test_reading_http_validation_and_content(library):
    with TestClient(create_web_app(library)) as client:
        assert client.get("/read").status_code == 200
        structure = client.get("/api/books/structure", params={"book": "book.md"}).json()
        assert structure["sections"][0]["section_id"] == "s0"
        for args, status in [
            ({"section_id": "s0"}, 200),
            ({"section_id": "missing"}, 404),
            ({"section": "正文"}, 400),
            ({"section_id": "s1", "book_hash": "old"}, 409),
            ({"section_id": "s1", "offset": "bad"}, 400),
        ]:
            response = client.get("/api/books/content", params={"book": "book.md", **args})
            assert response.status_code == status
        assert client.get("/api/books/content", params={"book": "../secret"}).status_code == 404
        assert client.get("/api/books/content").status_code == 400


def test_changed_source_never_silently_reads_old_snapshot(library):
    book = library.library_path / "book.md"
    book.write_text("# 新版本\n内容已变更。", encoding="utf-8")
    with pytest.raises(reading.ReadingError, match="文件已变更"):
        reading.structure(library, "book.md")


def test_config_and_schema_changes_rebuild(library):
    assert refresh_all_indexes(library).skipped == ["book.md"]
    assert refresh_all_indexes(replace(library, chunk_size=90)).built == ["book.md"]
    folder = get_book_index_dir(library.index_dir, Path("book.md"))
    (folder / "reading.json").unlink()
    assert refresh_all_indexes(library).built == ["book.md"]


def test_same_source_new_chunk_policy_rejects_old_position(library):
    before = reading.read_book(library, "book.md")
    changed = replace(library, chunk_size=90)
    refresh_all_indexes(changed)
    after = reading.read_book(changed, "book.md")
    assert before["book_hash"] == after["book_hash"]
    assert before["index_revision"] != after["index_revision"]
    with pytest.raises(reading.ReadingError, match="索引修订已变更"):
        reading.passage(changed, "book.md", 1, before["book_hash"],
                        index_revision=before["index_revision"])
    with pytest.raises(reading.ReadingError, match="index_revision"):
        reading.passage(changed, "book.md", 1, before["book_hash"])
    with pytest.raises(reading.ReadingError, match="索引修订已变更"):
        reading.section_content(changed, "book.md", section_id="s1",
                                index_revision=before["index_revision"])
    with TestClient(create_web_app(changed)) as client:
        response = client.get("/api/books/structure", params={"book": "book.md",
                               "index_revision": before["index_revision"]})
        assert response.status_code == 409


def test_large_context_never_clips_a_normal_sized_match(library):
    # A 14,999-character preceding paragraph must not consume the response budget
    # and leave only the first character of the requested match.
    book = library.library_path / "book.md"
    book.write_text("# 正文\n" + "前" * 14999 + "\n\n命中原文段落。", encoding="utf-8")
    build_book_index(book, library)
    payload = reading.read_book(library, "book.md")
    anchor = payload["passages"][-1]
    result = reading.passage(library, "book.md", anchor["position"], payload["book_hash"],
                             index_revision=payload["index_revision"])
    assert result["start_char"] <= anchor["start_char"]
    assert result["end_char"] >= anchor["end_char"]
    assert len(result["text"]) <= 15000


def test_invalid_mapping_does_not_replace_previous_index(library, monkeypatch):
    folder = get_book_index_dir(library.index_dir, Path("book.md"))
    previous = (folder / "reading.json").read_bytes()
    original = index.split_book

    def broken(*args, **kwargs):
        docs = original(*args, **kwargs)
        docs[0].metadata["start_char"] = 999999
        return docs

    monkeypatch.setattr(index, "split_book", broken)
    with pytest.raises(ValueError, match="定位"):
        build_book_index(library.library_path / "book.md", library)
    assert (folder / "reading.json").read_bytes() == previous


@pytest.mark.parametrize("damage", [
    "top-level", "null-section", "duplicate-section", "unknown-section", "out-of-bounds",
])
def test_corrupt_reading_snapshot_returns_409_and_refresh_rebuilds(library, damage, monkeypatch):
    folder = get_book_index_dir(library.index_dir, Path("book.md"))
    snapshot_path = folder / "reading.json"
    payload = json.loads(snapshot_path.read_text(encoding="utf-8"))
    if damage == "top-level":
        payload = []
    elif damage == "null-section":
        payload["sections"][0] = None
    elif damage == "duplicate-section":
        payload["sections"][1]["section_id"] = payload["sections"][0]["section_id"]
    elif damage == "unknown-section":
        payload["passages"][0]["section_id"] = "missing"
    else:
        anchor = payload["passages"][0]
        section = next(s for s in payload["sections"] if s["section_id"] == anchor["section_id"])
        anchor["end_char"] = len(section["text"]) + 1
    snapshot_path.write_text(json.dumps(payload), encoding="utf-8")
    with TestClient(create_web_app(library)) as client:
        response = client.get("/api/books/structure", params={"book": "book.md"})
        assert response.status_code == 409
        assert "快照缺失或损坏" in response.json()["detail"]
    monkeypatch.setattr(index, "load_llm", lambda: pytest.fail("snapshot repair must not call LLM"))
    result = refresh_all_indexes(library)
    assert result.built == ["book.md"]
    assert result.skipped == []
    payload = reading.read_book(library, "book.md")
    assert "附文必须保留。" == payload["sections"][0]["text"]
    assert refresh_all_indexes(library).skipped == ["book.md"]


def test_snapshot_is_valid_json(library):
    folder = get_book_index_dir(library.index_dir, Path("book.md"))
    payload = json.loads((folder / "reading.json").read_text(encoding="utf-8"))
    assert len({s["section_id"] for s in payload["sections"]}) == len(payload["sections"])


def test_unchanged_text_rebuild_does_not_reencode(library, monkeypatch):
    monkeypatch.setattr(FakeHashEmbeddings, "embed_documents",
                        lambda *_: pytest.fail("identical text should reuse vectors"))
    build_book_index(library.library_path / "book.md", library)
    test_fulltext_and_every_chunk_anchor(library)


def test_corrupt_old_vectors_can_be_rebuilt(library):
    folder = get_book_index_dir(library.index_dir, Path("book.md"))
    (folder / "index.faiss").write_bytes(b"corrupt")
    build_book_index(library.library_path / "book.md", library)
    test_fulltext_and_every_chunk_anchor(library)


def test_reading_refuses_catalog_path_outside_library(library, monkeypatch):
    meta = index.BookIndexMeta("../outside.md", "hash", "zh", "model", 1, "now")
    monkeypatch.setattr(reading, "_list_indexed_metas", lambda *_: [meta])
    with pytest.raises(reading.ReadingError, match="之外"):
        reading.structure(library, "../outside.md")


def test_explicit_parent_keeps_legacy_subtree_read(library):
    book = library.library_path / "book.md"
    book.write_text("# 根\n引言。\n## 甲节\n甲节正文。\n## 乙节\n乙节正文。", encoding="utf-8")
    build_book_index(book, library)
    out = mcp_server.get_section_content("book.md", "根", config=library)
    assert "引言。\n甲节正文。\n乙节正文。" in out
    assert "聚合 3 节" in out


def test_concepts_discover_across_books_with_coverage(library, monkeypatch):
    from book_rag.rag.concepts import Concept, build_concept_index

    (library.library_path / "other.md").write_text("# 其他方法\n其他方法的正文。", encoding="utf-8")
    (library.library_path / "workspaces.yaml").write_text(
        "workspaces:\n  methods:\n    label: 方法\n    genre: knowledge\nbooks:\n"
        "  book.md:\n    workspaces: [methods]\n  other.md:\n    workspaces: [methods]\n",
        encoding="utf-8",
    )
    refresh_all_indexes(library)
    monkeypatch.setattr(mcp_server, "get_embeddings", lambda _: FakeHashEmbeddings())
    for source in ("book.md", "other.md"):
        payload = reading.read_book(library, source)
        folder = get_book_index_dir(library.index_dir, Path(source))
        anchor = payload["passages"][0]
        section = reading.select_section(payload, anchor["section_id"])
        concepts = [Concept("探索方法：先小规模尝试", "framework", section["path"],
                            anchor["position"], source)]
        build_concept_index(concepts, FakeHashEmbeddings(), folder)
        (folder / "summary_status.json").write_text(json.dumps({
            "concepts_complete": True, "book_hash": payload["book_hash"],
            "genre": "knowledge", "concept_count": 1,
        }), encoding="utf-8")
    out = mcp_server.retrieve_concepts("探索", books=["book.md", "other.md"],
                                      group_by_book=True, top_k=2, config=library)
    assert "## book.md" in out and "## other.md" in out
    assert "不是原文证据" in out and out.count("book_hash:") == 2
    with pytest.raises(ValueError, match="覆盖"):
        mcp_server.retrieve_concepts("探索", books=["book.md", "other.md"], top_k=1, config=library)
    with pytest.raises(ValueError, match="同时"):
        mcp_server.retrieve_concepts("探索", "book.md", books=["other.md"], config=library)
    assert "不扩大到全库" in mcp_server.retrieve_concepts("探索", books=[], config=library)
