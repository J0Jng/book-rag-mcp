"""Merge Book-RAG into an explicitly selected Hermes home, preserving existing settings."""

from __future__ import annotations

import argparse
import shutil
from datetime import UTC, datetime
from pathlib import Path

import yaml

from book_rag.instructions import PLAYBOOK

START = "<!-- BOOK-RAG RESEARCH START -->"
END = "<!-- BOOK-RAG RESEARCH END -->"


def setup(home: Path, project: Path, uv: str, reader_url: str) -> dict:
    home, project = home.resolve(), project.resolve()
    config_path, soul_path = home / "config.yaml", home / "SOUL.md"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    soul = soul_path.read_text(encoding="utf-8") if soul_path.exists() else ""
    if (START in soul) != (END in soul):
        raise ValueError("Book-RAG 指令标记不完整，请先修复 SOUL.md")
    block = START + "\n" + PLAYBOOK + "\n" + END
    if START in soul:
        a, b = soul.index(START), soul.index(END) + len(END)
        new_soul = soul[:a] + block + soul[b:]
    else:
        new_soul = soul + "\n\n" + block + "\n"
    if len(new_soul) > int(config.get("context_file_max_chars", 20000)):
        raise ValueError("追加指令将超出 Hermes 上下文文件上限，请调整所选 profile")
    servers = config.setdefault("mcp_servers", {})
    target = {
        "command": uv,
        "args": ["--directory", str(project), "run", "book-rag-mcp"],
        "env": {"BOOK_RAG_LIBRARY": str(project / "books"),
                "BOOK_RAG_READER_BASE_URL": reader_url.rstrip("/")},
    }
    # Preserve per-server options (timeouts, enabled tools), replace only our transport.
    existing = dict(servers.get("book-rag") or {})
    existing.pop("url", None)
    existing.update(target)
    if servers.get("book-rag") == existing and new_soul == soul:
        return {"status": "unchanged", "home": str(home)}
    backup = home / "backups" / ("book-rag-" + datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ"))
    backup.mkdir(parents=True)
    for path in (config_path, soul_path):
        if path.exists():
            shutil.copy2(path, backup / path.name)
    servers["book-rag"] = existing
    config_path.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False),
                           encoding="utf-8")
    soul_path.write_text(new_soul, encoding="utf-8")
    return {"status": "configured", "home": str(home), "backup": str(backup),
            "instruction_chars": len(new_soul)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", type=Path, required=True)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--uv", default=shutil.which("uv"))
    parser.add_argument("--reader-url", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    if not args.uv:
        parser.error("uv 未找到，请用 --uv 指定绝对路径")
    print(setup(args.home, args.project, args.uv, args.reader_url))


if __name__ == "__main__":
    main()
