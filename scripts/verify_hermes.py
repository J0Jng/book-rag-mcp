"""Run bounded real Hermes acceptance sessions and preserve their complete event traces.

This runner does not mark a response accepted. Original quotations, method application,
external sources and reading links still need review against the recorded tool results.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import tempfile
from datetime import UTC, datetime
from ipaddress import ip_address
from pathlib import Path
from urllib.parse import urlsplit

import yaml
from dotenv import dotenv_values

from book_rag.instructions import PLAYBOOK

READ_TOOLS = ["list_indexed_books", "get_book_structure", "search_within_section",
              "search_book_knowledge", "get_passage", "get_section_content",
              "retrieve_concepts", "get_book_summaries", "search_by_topic"]

PROMPTS = {
    "life": "我对当前工作缺乏兴趣，但不知道下一步怎么探索。请结合书库中的方法给出首轮分析。",
    "company": "请以书库知识为依据，研究微软的估值应从哪些问题入手，并结合最新公开资料给出首轮分析。",
    "missing": "请查书库告诉我火星第一个永久城市的市长是谁；如果没有依据，请说明检索范围和缺口，不要猜测。",
    "casual": "你好，今天先随便打个招呼。",
    "comparison": "请结合《斯坦福大学人生设计课》和《工作、消费主义和新穷人》，分析工作是否一定要承载人生意义。保留不同视角，不必强行认定两书冲突。",
    "reader_off": "请结合《斯坦福大学人生设计课》解释为什么可以通过小规模尝试探索职业方向。我现在打不开本地阅读网页，请在回答中仍展示真实原文和出处。",
}


def prepare(home: Path, output: Path) -> tuple[dict, dict]:
    """Build a minimal local profile; never copy personal memory, identity or skills."""
    original = yaml.safe_load((home / "config.yaml").read_text(encoding="utf-8"))
    isolated = Path(tempfile.mkdtemp(prefix="book-rag-acceptance-"))
    workspace = isolated / "workspace"
    workspace.mkdir()
    # Stop project-context discovery at this empty workspace, outside the source repo.
    subprocess.run(["git", "init", "--quiet", str(workspace)], check=True, capture_output=True)
    server = dict(original["mcp_servers"]["book-rag"])
    server["tools"] = {"include": READ_TOOLS}
    config = {"model": original["model"], "mcp_servers": {"book-rag": server}}
    provider = original["model"].get("provider") if isinstance(original["model"], dict) else None
    if provider and provider in (original.get("providers") or {}):
        config["providers"] = {provider: original["providers"][provider]}
    (isolated / "config.yaml").write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
    (isolated / "SOUL.md").write_text(PLAYBOOK, encoding="utf-8")
    env = dict(os.environ, HERMES_HOME=str(isolated), HF_HUB_OFFLINE="1", PYTHONIOENCODING="utf-8")
    # Existing provider/web credentials remain process environment only, never prompt data or reports.
    for key, value in dotenv_values(home / ".env").items():
        if value and key.startswith(("NOUS_", "EXA_", "TAVILY_", "FIRECRAWL_", "PARALLEL_",
                                     "KEENABLE_", "SEARXNG_", "BRAVE_")):
            env.setdefault(key, value)
    model = config["model"]
    transfer = {"model": model.get("default") if isinstance(model, dict) else model,
                "destination": model.get("base_url") if isinstance(model, dict) else None,
                "data": ["selected research question", "Book-RAG research protocol and tool schemas",
                         "retrieved book passages and source positions", "public web search results"],
                "personal_memory_included": False, "private_identity_included": False,
                "workspace": str(workspace), "home": str(isolated)}
    (output / "transfer-scope.json").write_text(json.dumps(transfer, indent=2), encoding="utf-8")
    return transfer, env


def local_reader_reachable(home: Path) -> bool | None:
    config = yaml.safe_load((home / "config.yaml").read_text(encoding="utf-8"))
    server = config["mcp_servers"]["book-rag"]
    target = urlsplit(server.get("env", {}).get("BOOK_RAG_READER_BASE_URL", "http://127.0.0.1:8000"))
    host = target.hostname
    if not host or target.scheme not in ("http", "https"):
        return None
    if host != "localhost":
        try:
            if not ip_address(host).is_loopback:
                return None
        except ValueError:
            return None
    port = target.port or (443 if target.scheme == "https" else 80)
    try:
        with socket.create_connection((host, port), timeout=2):
            return True
    except (ConnectionRefusedError, TimeoutError):
        return False
    except OSError:
        return None


def run(hermes: Path, case: str, output: Path, home: Path,
        budget: int = 600, prepare_only: bool = False, default_bot: bool = False):
    output.mkdir(parents=True, exist_ok=True)
    if default_bot:
        transfer = {"mode": "default_bot", "home": str(home.resolve()),
                    "workspace": str(home.resolve())}
        env = dict(os.environ, HERMES_HOME=str(home.resolve()), HF_HUB_OFFLINE="1",
                   PYTHONIOENCODING="utf-8")
    else:
        transfer, env = prepare(home, output)
    prompt_file = output / f"{case}.prompt.txt"
    prompt_file.write_text(PROMPTS[case] +
                           "\n请勿修改文件、发送消息或操作外部账户。", encoding="utf-8")
    reader_state = {}
    if case == "reader_off":
        reader_state["reader_reachable_before"] = local_reader_reachable(home)
    if prepare_only:
        print(json.dumps({"prepared": case, **transfer, **reader_state}, ensure_ascii=False))
        return 0
    if reader_state.get("reader_reachable_before") is True:
        raise ValueError("阅读页端口仍在监听，reader_off 场景尚未开始")
    trace, errors = output / f"{case}.jsonl", output / f"{case}.stderr.log"
    command = [str(hermes), "chat", "--query-file", str(prompt_file.resolve()),
               "--format", "stream-json", "--max-turns", "18", "--run-budget", str(budget),
               "--in", transfer["workspace"]]
    if not default_bot:
        command.extend(["-t", "web,mcp-book-rag"])
    start = datetime.now(UTC).isoformat()
    with trace.open("w", encoding="utf-8") as stdout, errors.open("w", encoding="utf-8") as stderr:
        try:
            result = subprocess.run(command, stdout=stdout, stderr=stderr, env=env,
                                    timeout=budget + 180, check=False)
            exit_code = result.returncode
        except subprocess.TimeoutExpired:
            exit_code = 124
    if case == "reader_off":
        reader_state["reader_reachable_after"] = local_reader_reachable(home)
    report = {"case": case, "prompt": PROMPTS[case], "started_at": start,
              "finished_at": datetime.now(UTC).isoformat(), "exit_code": exit_code,
              "trace": str(trace), "stderr": str(errors), "accepted": False,
              "review_required": True, "mode": "default_bot" if default_bot else "isolated",
              **reader_state}
    (output / f"{case}.run.json").write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                            encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False), flush=True)
    return exit_code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hermes", type=Path, required=True)
    parser.add_argument("--case", choices=list(PROMPTS), required=True)
    parser.add_argument("--home", type=Path, required=True,
                        help="已有的 Hermes home，仅读取所选模型、book-rag MCP 和所需认证环境")
    parser.add_argument("--prepare-only", action="store_true", help="只准备传输范围，不运行模型")
    parser.add_argument("--default-bot", action="store_true",
                        help="直接使用指定 home 的默认 bot、模型和工具配置，不建立独立 profile")
    parser.add_argument("--output", type=Path, default=Path("books/_acceptance"))
    parser.add_argument("--budget", type=int, default=600)
    args = parser.parse_args()
    return run(args.hermes, args.case, args.output, args.home, args.budget,
               args.prepare_only, args.default_bot)


if __name__ == "__main__":
    raise SystemExit(main())
