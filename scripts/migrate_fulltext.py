"""Restore previously dropped text, only when the old generated output is provable.

uv run python scripts/migrate_fulltext.py --baseline-ref <pre-migration-commit>
Use --apply after reviewing the dry-run report. Originals are never moved or edited.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import types
from datetime import UTC, datetime
from pathlib import Path

from book_rag.convert.markdown import epub_to_markdown, txt_to_markdown
from book_rag.io.atomic import write_json_atomic


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def restore(library: Path, baseline_ref: str, apply: bool = False) -> dict:
    library = library.resolve()
    dest = library / "library"
    map_path = dest / "_conversion.json"
    report = {"applied": apply, "baseline_ref": baseline_ref, "books": []}
    mapping = json.loads(map_path.read_text(encoding="utf-8"))
    # Execute the converter from a trusted, explicit local Git baseline to prove that
    # a legacy file was machine-generated, rather than overwrite possible user edits.
    source = subprocess.run(
        ["git", "show", f"{baseline_ref}:src/book_rag/convert/markdown.py"],
        check=True, capture_output=True, text=True, encoding="utf-8",
    ).stdout
    module = types.ModuleType("_book_rag_legacy_converter")
    sys.modules[module.__name__] = module
    # Explicit operator-selected local Git code, not book text or a remote payload.
    exec(compile(source, "<trusted legacy converter>", "exec"), module.__dict__)  # noqa: S102
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    backup = library / "_fulltext_backups" / stamp
    if apply:
        backup.mkdir(parents=True)
        shutil.copy2(map_path, backup / map_path.name)
    for entry in mapping["books"]:
        output = (dest / entry["output_name"]).resolve()
        if output.parent != dest.resolve():
            raise ValueError("转换记录的输出路径越界")
        candidates = [library / "_originals" / entry["source_name"],
                      library / entry["source_name"]]
        candidates = [p.resolve() for p in candidates if p.is_file()
                      and p.resolve().is_relative_to(library)]
        row = {"source": entry["source_name"], "output": entry["output_name"]}
        report["books"].append(row)
        if not candidates or not output.exists():
            row["status"] = "missing_original_or_output"
            continue
        original = candidates[0]
        if original.suffix.lower() not in (".epub", ".txt"):
            row["status"] = "manual_markdown_preserved"
            continue
        current = output.read_text(encoding="utf-8")
        fn = "epub_to_markdown" if original.suffix.lower() == ".epub" else "txt_to_markdown"
        fresh, conversion = (epub_to_markdown if fn == "epub_to_markdown"
                             else txt_to_markdown)(original)
        if current == fresh:
            row["status"] = "already_fulltext"
            continue
        old, _ = getattr(module, fn)(original)
        if current != old and digest(current) != entry.get("output_hash"):
            row["status"] = "possible_manual_edits_preserved"
            continue
        row.update(status="restored" if apply else "ready", before_hash=digest(current),
                   after_hash=digest(fresh), before_chars=len(current), after_chars=len(fresh))
        if apply:
            shutil.copy2(output, backup / output.name)
            temporary = output.with_suffix(".md.fulltext.tmp")
            temporary.write_text(fresh, encoding="utf-8")
            temporary.replace(output)
            entry.update(output_hash=digest(fresh), conversion_version=2,
                         dropped_docs=conversion.dropped_docs, dropped_chars=conversion.dropped_chars,
                         body_chars=conversion.body_chars, chapters=conversion.chapters)
    if apply:
        write_json_atomic(map_path, mapping)
        report["backup"] = str(backup)
        write_json_atomic(library / "_fulltext_migration.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, default=Path("books"))
    parser.add_argument("--baseline-ref", required=True)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    report = restore(args.library, args.baseline_ref, args.apply)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return int(any(row["status"] in {"missing_original_or_output", "possible_manual_edits_preserved"}
                   for row in report["books"]))


if __name__ == "__main__":
    raise SystemExit(main())
