"""Backup/idempotency and preservation of user settings and edited source text."""

import importlib.util
import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from book_rag.instructions import PLAYBOOK


def script(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_hermes_merge_preserves_settings_and_is_idempotent(tmp_path):
    setup = script("setup_hermes")
    home = tmp_path / "hermes"
    home.mkdir()
    cfg = {"model": {"default": "original-model"},
           "mcp_servers": {"other": {"command": "other-server"}}}
    original_config = yaml.safe_dump(cfg)
    (home / "config.yaml").write_text(original_config, encoding="utf-8")
    (home / "SOUL.md").write_text("My existing identity.\n", encoding="utf-8")
    result = setup.setup(home, tmp_path, "uv", "http://127.0.0.1:8000")
    backup = Path(result["backup"])
    assert (backup / "config.yaml").read_text(encoding="utf-8") == original_config
    assert (backup / "SOUL.md").read_text(encoding="utf-8") == "My existing identity.\n"
    config = yaml.safe_load((home / "config.yaml").read_text(encoding="utf-8"))
    assert config["model"] == cfg["model"]
    assert config["mcp_servers"]["other"] == cfg["mcp_servers"]["other"]
    soul = (home / "SOUL.md").read_text(encoding="utf-8")
    assert soul.startswith("My existing identity.") and PLAYBOOK in soul
    assert setup.setup(home, tmp_path, "uv", "http://127.0.0.1:8000")["status"] == "unchanged"
    assert len(list((home / "backups").iterdir())) == 1


def test_hermes_malformed_marker_leaves_files_untouched(tmp_path):
    setup = script("setup_hermes")
    (tmp_path / "config.yaml").write_text("{}", encoding="utf-8")
    (tmp_path / "SOUL.md").write_text(setup.START, encoding="utf-8")
    with pytest.raises(ValueError, match="不完整"):
        setup.setup(tmp_path, tmp_path, "uv", "http://127.0.0.1:8000")
    assert (tmp_path / "config.yaml").read_text(encoding="utf-8") == "{}"


def test_migration_preserves_manual_edits_and_backs_up_verified_outputs(tmp_path, monkeypatch):
    migration = script("migrate_fulltext")
    dest = tmp_path / "library"
    dest.mkdir()
    original = tmp_path / "original.txt"
    original.write_text("original", encoding="utf-8")
    output = dest / "book.md"
    output.write_text("my manual edits", encoding="utf-8")
    record = {"books": [{"source_name": "original.txt", "output_name": "book.md"}]}
    (dest / "_conversion.json").write_text(json.dumps(record), encoding="utf-8")
    legacy = "def txt_to_markdown(path):\n    return ('generated old text', None)\n"
    monkeypatch.setattr(migration.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout=legacy))
    conversion = SimpleNamespace(dropped_docs=[], dropped_chars=0, body_chars=10, chapters=1)
    monkeypatch.setattr(migration, "txt_to_markdown", lambda _: ("generated full text", conversion))
    report = migration.restore(tmp_path, "trusted-ref", apply=True)
    assert report["books"][0]["status"] == "possible_manual_edits_preserved"
    assert output.read_text(encoding="utf-8") == "my manual edits"
    output.write_text("generated old text", encoding="utf-8")
    preview = migration.restore(tmp_path, "trusted-ref")
    assert preview["books"][0]["status"] == "ready"
    assert output.read_text(encoding="utf-8") == "generated old text"
    report = migration.restore(tmp_path, "trusted-ref", apply=True)
    assert report["books"][0]["status"] == "restored"
    assert output.read_text(encoding="utf-8") == "generated full text"
    assert (Path(report["backup"]) / "book.md").read_text(encoding="utf-8") == "generated old text"
    assert original.read_text(encoding="utf-8") == "original"


def test_acceptance_profile_excludes_private_context(tmp_path, monkeypatch):
    monkeypatch.delenv("NOUS_API_KEY", raising=False)
    monkeypatch.delenv("UNRELATED_TOKEN", raising=False)
    verifier = script("verify_hermes")
    original = tmp_path / "original"
    original.mkdir()
    output = tmp_path / "output"
    output.mkdir()
    cfg = {"model": {"default": "model", "provider": "nous", "base_url": "https://example.test"},
           "mcp_servers": {"book-rag": {"command": "uv", "args": ["run", "book-rag-mcp"]},
                           "private-app": {"command": "never-copy"}}}
    (original / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    (original / "SOUL.md").write_text("PRIVATE IDENTITY", encoding="utf-8")
    (original / "memories").mkdir()
    (original / "memories" / "USER.md").write_text("PRIVATE MEMORY", encoding="utf-8")
    (original / ".env").write_text("NOUS_API_KEY=test-placeholder\nUNRELATED_TOKEN=private", encoding="utf-8")
    transfer, env = verifier.prepare(original, output)
    home = Path(transfer["home"])
    assert (home / "SOUL.md").read_text(encoding="utf-8") == PLAYBOOK
    assert not (home / "memories").exists() and not (home / ".env").exists()
    assert env["NOUS_API_KEY"] == "test-placeholder" and "UNRELATED_TOKEN" not in env
    assert not transfer["personal_memory_included"]
    copied = yaml.safe_load((home / "config.yaml").read_text(encoding="utf-8"))
    assert set(copied["mcp_servers"]) == {"book-rag"}
    assert "refresh_book_index" not in copied["mcp_servers"]["book-rag"]["tools"]["include"]


def test_default_bot_runner_keeps_existing_home_model_and_tools(tmp_path, monkeypatch):
    verifier = script("verify_hermes")
    commands = []

    def record(command, **kwargs):
        commands.append((command, kwargs["env"]))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(verifier.subprocess, "run", record)
    monkeypatch.setattr(verifier, "prepare", lambda *_: pytest.fail("must use default bot"))
    home = tmp_path / "default-home"
    output = tmp_path / "evidence"
    assert verifier.run(Path("hermes.cmd"), "life", output, home, default_bot=True) == 0
    assert len(commands) == 1
    command, env = commands[0]
    assert env["HERMES_HOME"] == str(home.resolve())
    assert command[command.index("--in") + 1] == str(home.resolve())
    assert "-m" not in command and "--model" not in command and "-t" not in command
    result = json.loads((output / "life.run.json").read_text(encoding="utf-8"))
    assert result["mode"] == "default_bot" and not result["accepted"]


@pytest.mark.parametrize("connection_error", [ConnectionRefusedError, TimeoutError])
def test_reader_off_runner_checks_local_port_before_and_after(tmp_path, monkeypatch, connection_error):
    verifier = script("verify_hermes")
    (tmp_path / "config.yaml").write_text(yaml.safe_dump({
        "mcp_servers": {"book-rag": {"env": {"BOOK_RAG_READER_BASE_URL": "http://127.0.0.1:7878"}}},
    }), encoding="utf-8")
    events = []

    def offline(address, **kwargs):
        events.append(address)
        raise connection_error

    def run(*args, **kwargs):
        events.append("hermes")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(verifier.socket, "create_connection", offline)
    monkeypatch.setattr(verifier.subprocess, "run", run)
    assert verifier.run(Path("hermes.cmd"), "reader_off", tmp_path, tmp_path, default_bot=True) == 0
    assert events == [("127.0.0.1", 7878), "hermes", ("127.0.0.1", 7878)]
    record = json.loads((tmp_path / "reader_off.run.json").read_text(encoding="utf-8"))
    assert record["reader_reachable_before"] is record["reader_reachable_after"] is False


def test_reader_off_runner_detects_a_live_local_reader(tmp_path, monkeypatch):
    verifier = script("verify_hermes")
    monkeypatch.setattr(verifier, "local_reader_reachable", lambda _: True)
    monkeypatch.setattr(verifier.subprocess, "run", lambda *a, **kw: pytest.fail("reader is live"))
    with pytest.raises(ValueError, match="端口仍在监听"):
        verifier.run(Path("hermes.cmd"), "reader_off", tmp_path, tmp_path, default_bot=True)


def test_review_accepts_no_tools_only_for_the_recorded_session(tmp_path, monkeypatch):
    reviewer = script("review_hermes")
    monkeypatch.setattr(reviewer, "_list_indexed_metas", lambda *_: [])
    config = SimpleNamespace(index_dir=tmp_path, library_path=tmp_path)
    trace = tmp_path / "casual.jsonl"
    final = {"type": "result", "session_id": "casual-session", "text": "你好！"}
    trace.write_text(json.dumps(final), encoding="utf-8")
    with sqlite3.connect(tmp_path / "state.db") as connection:
        connection.executescript("""
            CREATE TABLE sessions (id TEXT PRIMARY KEY);
            CREATE TABLE messages (id INTEGER, tool_name TEXT, content TEXT, tool_call_id TEXT,
                                   session_id TEXT, role TEXT);
            INSERT INTO messages VALUES (1, 'mcp__book_rag__list_indexed_books', 'test', 'call',
                                         'other-session', 'tool');
        """)
        with pytest.raises(ValueError, match="找不到指定测试会话"):
            reviewer.review(trace, config, tmp_path)
        connection.execute("INSERT INTO sessions VALUES (?)", (final["session_id"],))
    review = reviewer.review(trace, config, tmp_path)
    assert review["stored_tool_messages"] == 0 and not review["book_rag_used"]
    trace.write_text("\n".join(map(json.dumps, [
        {"type": "tool_use", "name": "mcp__book_rag__list_indexed_books"}, final,
    ])), encoding="utf-8")
    with pytest.raises(ValueError, match="日志有工具活动"):
        reviewer.review(trace, config, tmp_path)
