#!/usr/bin/env python3
"""CLI chatbot backed by a local Ollama model, with rich terminal formatting
and a small agent loop (web search + URL fetch).

Loads a system prompt from `system_prompt.md` next to this script. Streams
responses as live markdown. When the model decides to call a tool, the call
and its result are shown inline, then the model is re-invoked until it
produces a tool-free reply (or hits MAX_AGENT_STEPS).

Env vars:
  OLLAMA_MODEL  default: gemma4:26b
  OLLAMA_URL    default: http://localhost:11434

Commands:
  /help              show this list
  /exit              quit
  /reset             clear history (keep system prompt)
  /reload            reread system_prompt.md and reset history
  /system            print the current system prompt
  /model             list installed ollama models
  /model <name>      switch to a model (clears history)
  /model <name> keep switch to a model, keeping history
  /tools             list tools available to the agent
  /tools on|off      enable / disable tool access
  /retry             regenerate the last response
  /save [name]       save conversation as JSON (default: timestamped)
  /load <name>       load a conversation
  /sessions          list saved sessions
  /history           show conversation history
  \"\"\"                start a multi-line input (close with another \"\"\")
"""

# `readline` enables arrow-key history, line editing, and tab completion at
# the input() prompt. Imported for its side effects too.
import readline

import argparse
import atexit
import datetime as dt
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from rich.console import Console, Group
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Prompt
from rich.spinner import Spinner
from rich.table import Table
from rich.text import Text

from latex import preprocess as preprocess_latex
from tools import TOOL_FUNCS, TOOL_SCHEMAS


def render_markdown(text: str) -> Markdown:
    """Wrap rich.Markdown with LaTeX preprocessing for terminal display."""
    return Markdown(preprocess_latex(text))

OLLAMA_BASE = os.environ.get("OLLAMA_URL", "http://localhost:11434").rstrip("/")
OLLAMA_CHAT_URL = f"{OLLAMA_BASE}/api/chat"
OLLAMA_TAGS_URL = f"{OLLAMA_BASE}/api/tags"

DEFAULT_MODEL = os.environ.get("OLLAMA_MODEL", "gemma4:26b")
SCRIPT_DIR = Path(__file__).parent
SYSTEM_PROMPT_FILE = SCRIPT_DIR / "system_prompt.md"
SESSIONS_DIR = SCRIPT_DIR / "sessions"
HISTORY_FILE = Path.home() / ".gemma-chat-history"
MAX_AGENT_STEPS = 6
MAX_FILE_EXPAND_CHARS = 20_000  # Hard cap per @file inclusion.
FALLBACK_CONTEXT_LENGTH = 8192  # Used if /api/show can't tell us.

# Used in place of the real system prompt when tools are disabled, so the model
# isn't told it has tools it can't use (which causes it to emit tool_calls the
# parser then tries to execute).
NO_TOOLS_SYSTEM_PROMPT = (
    "You are a helpful, concise conversational assistant running locally on "
    "the user's machine. Answer from your own knowledge. Be honest and direct "
    "about what you don't know rather than guessing."
)

console = Console()


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------


class ChatState:
    """Mutable chat session state. Kept in one object so commands can read and
    mutate it cleanly."""

    def __init__(self, model: str, system: str) -> None:
        self.model = model
        self.system = system
        self.messages: list[dict] = [{"role": "system", "content": system}]
        self.tools_enabled = True
        # Stats from the most recent completed model call.
        self.last_prompt_tokens = 0
        self.last_eval_tokens = 0
        self.last_tok_per_sec = 0.0

    def reset_history(self) -> None:
        self.messages = [{"role": "system", "content": self.system}]

    def reload_system(self) -> None:
        self.system = load_system_prompt()
        self.reset_history()


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------


def load_system_prompt() -> str:
    if SYSTEM_PROMPT_FILE.exists():
        return SYSTEM_PROMPT_FILE.read_text().strip()
    return "You are a helpful assistant."


# ---------------------------------------------------------------------------
# Ollama API
# ---------------------------------------------------------------------------


def list_installed_models() -> list[dict]:
    """GET /api/tags -> list of installed model dicts (name, size, modified_at)."""
    req = urllib.request.Request(OLLAMA_TAGS_URL)
    with urllib.request.urlopen(req, timeout=5) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data.get("models", [])


_context_length_cache: dict[str, int] = {}


def get_context_length(model: str) -> int:
    """Return the max context window for a model. Cached per process.

    Ollama's /api/show returns a `model_info` dict whose keys look like
    `gemma4.context_length` or `llama.context_length` depending on the
    architecture. We scan for any *.context_length key.
    """
    if model in _context_length_cache:
        return _context_length_cache[model]
    ctx = FALLBACK_CONTEXT_LENGTH
    try:
        req = urllib.request.Request(
            f"{OLLAMA_BASE}/api/show",
            data=json.dumps({"name": model}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        model_info = data.get("model_info", {}) or {}
        for k, v in model_info.items():
            if k.endswith(".context_length"):
                ctx = int(v)
                break
    except Exception:
        pass
    _context_length_cache[model] = ctx
    return ctx


def resolve_model_name(query: str) -> str | None:
    """Resolve a (possibly partial) model name against installed models.
    Prefers exact match, falls back to unique substring match."""
    try:
        models = [m["name"] for m in list_installed_models()]
    except Exception:
        return query  # Let the chat call fail naturally if ollama is down.

    if query in models:
        return query

    hits = [m for m in models if query in m]
    if len(hits) == 1:
        return hits[0]
    if len(hits) > 1:
        console.print(f"[yellow]'{query}' is ambiguous. Matches:[/]")
        for m in hits:
            console.print(f"  {m}")
        return None
    console.print(f"[red]no model matches '{query}'.[/] try /model to see installed.")
    return None


def stream_one_call(state: ChatState) -> dict:
    """Make one streaming Ollama call. Returns an assistant message dict
    containing 'content' and (optionally) 'tool_calls'."""
    # When tools are disabled, swap the tool-aware system prompt for a
    # pure-chat one so the model doesn't emit tool_call tags it can't execute.
    if state.tools_enabled:
        messages_to_send = state.messages
    else:
        messages_to_send = [
            {"role": "system", "content": NO_TOOLS_SYSTEM_PROMPT},
            *state.messages[1:],  # skip the original system message
        ]

    payload: dict = {
        "model": state.model,
        "messages": messages_to_send,
        "stream": True,
    }
    if state.tools_enabled:
        payload["tools"] = TOOL_SCHEMAS

    req = urllib.request.Request(
        OLLAMA_CHAT_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )

    content_buffer: list[str] = []
    tool_calls: list[dict] = []
    final_chunk: dict = {}

    spinner = Spinner("dots", text=Text("thinking…", style="dim"))

    with Live(
        spinner,
        console=console,
        refresh_per_second=15,
        vertical_overflow="visible",
    ) as live:
        with urllib.request.urlopen(req) as resp:
            for raw in resp:
                line = raw.decode("utf-8").strip()
                if not line:
                    continue
                chunk = json.loads(line)
                msg = chunk.get("message", {})

                piece = msg.get("content", "")
                if piece:
                    content_buffer.append(piece)
                    live.update(render_markdown("".join(content_buffer)))

                tcs = msg.get("tool_calls")
                if tcs:
                    tool_calls.extend(tcs)

                if chunk.get("done"):
                    final_chunk = chunk
                    break

        if not content_buffer:
            if tool_calls:
                live.update(Text("(deciding to call a tool…)", style="dim italic"))
            else:
                live.update(Text("(no response)", style="dim italic"))

    # Record stats from the done chunk. Ollama reports durations in nanoseconds.
    state.last_prompt_tokens = int(final_chunk.get("prompt_eval_count", 0))
    state.last_eval_tokens = int(final_chunk.get("eval_count", 0))
    eval_duration_ns = int(final_chunk.get("eval_duration", 0))
    if eval_duration_ns > 0 and state.last_eval_tokens > 0:
        state.last_tok_per_sec = state.last_eval_tokens / (eval_duration_ns / 1e9)
    else:
        state.last_tok_per_sec = 0.0

    assistant_msg: dict = {"role": "assistant", "content": "".join(content_buffer)}
    if tool_calls:
        assistant_msg["tool_calls"] = tool_calls
    return assistant_msg


# ---------------------------------------------------------------------------
# Tool execution
# ---------------------------------------------------------------------------


def execute_tool_call(tc: dict) -> str:
    """Run one tool call and return its string result. Displays the call."""
    fn = tc.get("function", {})
    name = fn.get("name", "")
    args = fn.get("arguments", {})

    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            args = {}

    arg_preview = ", ".join(f"{k}={v!r}" for k, v in args.items())
    if len(arg_preview) > 120:
        arg_preview = arg_preview[:117] + "…"
    console.print(f"[yellow]→[/] [bold yellow]{name}[/]([dim]{arg_preview}[/])")

    func = TOOL_FUNCS.get(name)
    if func is None:
        result = f"Unknown tool: {name}"
    else:
        try:
            result = func(**args)
        except Exception as e:
            result = f"Tool error: {e}"

    if not isinstance(result, str):
        result = json.dumps(result)

    preview = result.strip().splitlines()[0] if result.strip() else "(empty)"
    if len(preview) > 100:
        preview = preview[:97] + "…"
    extra = f" [dim]({len(result)} chars)[/]" if len(result) > 100 or "\n" in result else ""
    console.print(f"  [green]✓[/] [dim]{preview}[/]{extra}\n")

    return result


def agent_turn(state: ChatState) -> tuple[float, int]:
    """Run the agent loop for one user turn. Returns (wall_seconds, tool_call_count)."""
    console.print("[bold magenta]bot[/]")
    started = time.perf_counter()
    tool_call_count = 0

    for _ in range(MAX_AGENT_STEPS):
        try:
            assistant_msg = stream_one_call(state)
        except urllib.error.URLError as e:
            console.print(f"[red]connection error:[/] {e}. is ollama running?\n")
            return time.perf_counter() - started, tool_call_count
        except Exception as e:
            console.print(f"[red]error:[/] {e}\n")
            return time.perf_counter() - started, tool_call_count

        # Belt-and-suspenders: if tools are off, strip any tool_calls the
        # model still managed to emit so we never accidentally execute them.
        if not state.tools_enabled:
            assistant_msg.pop("tool_calls", None)

        state.messages.append(assistant_msg)

        tool_calls = assistant_msg.get("tool_calls") or []
        if not tool_calls:
            return time.perf_counter() - started, tool_call_count

        for tc in tool_calls:
            result = execute_tool_call(tc)
            state.messages.append({"role": "tool", "content": result})
            tool_call_count += 1

    console.print(f"[yellow]hit max agent steps ({MAX_AGENT_STEPS}); stopping.[/]\n")
    return time.perf_counter() - started, tool_call_count


# ---------------------------------------------------------------------------
# UI helpers
# ---------------------------------------------------------------------------


def print_banner(state: ChatState) -> None:
    header = Text.assemble(
        ("gemma-chat", "bold magenta"),
        ("  ·  model: ", "dim"),
        (state.model, "bold"),
        ("  ·  tools: ", "dim"),
        ("on" if state.tools_enabled else "off", "bold yellow" if state.tools_enabled else "bold red"),
    )
    hint = Text("type /help for commands", style="dim")
    console.print(Panel(Group(header, hint), border_style="magenta", padding=(0, 1)))
    console.print()


HELP_ROWS: list[tuple[str, str]] = [
    ("/help", "show this list"),
    ("/exit", "quit"),
    ("/reset", "clear history (keep system prompt)"),
    ("/reload", "reread system_prompt.md and reset history"),
    ("/system", "print the current system prompt"),
    ("/model", "list installed ollama models"),
    ("/model <name>", "switch model (clears history)"),
    ("/model <name> keep", "switch model, keep history"),
    ("/tools", "list available tools"),
    ("/tools on|off", "enable / disable tool access"),
    ("/retry", "regenerate the last response"),
    ("/save [name]", "save conversation as JSON"),
    ("/load <name>", "load a saved conversation"),
    ("/sessions", "list saved sessions"),
    ("/history", "show conversation history"),
    ('"""', 'start multi-line input (end with """)'),
    ("@path/to/file", "inline a file into your message"),
    ("TAB", "complete commands, models, sessions, @paths"),
]


def print_help() -> None:
    table = Table(show_header=False, box=None, padding=(0, 2))
    table.add_column("cmd", style="bold cyan")
    table.add_column("desc", style="dim")
    for cmd, desc in HELP_ROWS:
        table.add_row(cmd, desc)
    console.print(
        Panel(table, title="[bold]commands[/]", border_style="cyan", padding=(0, 1))
    )
    console.print()


def print_tools() -> None:
    lines = []
    for schema in TOOL_SCHEMAS:
        fn = schema["function"]
        lines.append(f"**{fn['name']}** — {fn['description']}")
    console.print(
        Panel(
            Markdown("\n\n".join(lines)),
            title="[bold]tools[/]",
            border_style="yellow",
            padding=(0, 1),
        )
    )
    console.print()


def print_model_list(current: str) -> None:
    try:
        models = list_installed_models()
    except Exception as e:
        console.print(f"[red]failed to list models:[/] {e}")
        return

    table = Table(show_header=True, header_style="bold magenta", box=None, padding=(0, 2))
    table.add_column("", style="bold")
    table.add_column("model")
    table.add_column("size", justify="right", style="dim")
    table.add_column("modified", style="dim")

    for m in sorted(models, key=lambda x: x["name"]):
        name = m["name"]
        size_gb = m.get("size", 0) / 1e9
        modified = m.get("modified_at", "")[:10]
        marker = "●" if name == current else " "
        style = "bold green" if name == current else ""
        table.add_row(marker, Text(name, style=style), f"{size_gb:.1f} GB", modified)

    console.print(Panel(table, title="[bold]installed models[/]", border_style="cyan", padding=(0, 1)))
    console.print()


def print_history(state: ChatState) -> None:
    if len(state.messages) <= 1:
        console.print("[dim](no messages yet)[/]\n")
        return
    for msg in state.messages[1:]:  # skip system
        role = msg["role"]
        content = msg.get("content", "")
        if role == "user":
            console.print(f"[bold cyan]you:[/] {content}")
        elif role == "assistant":
            if content:
                console.print("[bold magenta]bot:[/]")
                console.print(render_markdown(content))
            if msg.get("tool_calls"):
                for tc in msg["tool_calls"]:
                    fn = tc.get("function", {})
                    console.print(f"  [yellow]→ {fn.get('name')}({fn.get('arguments')})[/]")
        elif role == "tool":
            preview = content.strip().splitlines()[0] if content.strip() else "(empty)"
            if len(preview) > 80:
                preview = preview[:77] + "…"
            console.print(f"  [dim green]✓ {preview}[/]")
    console.print()


# ---------------------------------------------------------------------------
# Session save/load
# ---------------------------------------------------------------------------


def save_session(state: ChatState, name: str | None) -> None:
    SESSIONS_DIR.mkdir(exist_ok=True)
    if not name:
        name = dt.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    if not name.endswith(".json"):
        name += ".json"
    path = SESSIONS_DIR / name

    payload = {
        "model": state.model,
        "tools_enabled": state.tools_enabled,
        "created_at": dt.datetime.now().isoformat(timespec="seconds"),
        "messages": state.messages,
    }
    path.write_text(json.dumps(payload, indent=2))
    console.print(f"[green]saved[/] [bold]{path.name}[/] [dim]({len(state.messages)} messages)[/]\n")


def load_session(state: ChatState, name: str) -> None:
    if not name.endswith(".json"):
        name += ".json"
    path = SESSIONS_DIR / name
    if not path.exists():
        console.print(f"[red]not found:[/] {path}")
        return
    try:
        payload = json.loads(path.read_text())
    except Exception as e:
        console.print(f"[red]failed to read session:[/] {e}")
        return

    state.model = payload.get("model", state.model)
    state.tools_enabled = payload.get("tools_enabled", state.tools_enabled)
    state.messages = payload.get("messages", state.messages)
    if state.messages and state.messages[0]["role"] == "system":
        state.system = state.messages[0]["content"]
    console.print(
        f"[green]loaded[/] [bold]{path.name}[/] [dim]({len(state.messages)} messages, "
        f"model={state.model})[/]\n"
    )


def list_sessions() -> None:
    if not SESSIONS_DIR.exists():
        console.print("[dim](no sessions saved)[/]\n")
        return
    files = sorted(SESSIONS_DIR.glob("*.json"), reverse=True)
    if not files:
        console.print("[dim](no sessions saved)[/]\n")
        return
    table = Table(show_header=True, header_style="bold cyan", box=None, padding=(0, 2))
    table.add_column("name")
    table.add_column("model", style="dim")
    table.add_column("msgs", justify="right", style="dim")
    table.add_column("saved", style="dim")
    for f in files:
        try:
            data = json.loads(f.read_text())
            model = data.get("model", "?")
            msgs = len(data.get("messages", []))
            created = data.get("created_at", "")[:16]
        except Exception:
            model, msgs, created = "?", 0, ""
        table.add_row(f.stem, model, str(msgs), created)
    console.print(Panel(table, title="[bold]sessions[/]", border_style="cyan", padding=(0, 1)))
    console.print()


# ---------------------------------------------------------------------------
# Retry
# ---------------------------------------------------------------------------


def retry_last(state: ChatState) -> bool:
    """Remove the last assistant turn (plus any tool messages after the last
    user message) so we can regenerate. Returns True if there was something to
    retry."""
    # Find the last user message.
    last_user_idx = None
    for i in range(len(state.messages) - 1, -1, -1):
        if state.messages[i]["role"] == "user":
            last_user_idx = i
            break
    if last_user_idx is None:
        return False
    # Drop everything after the last user message.
    state.messages = state.messages[: last_user_idx + 1]
    return True


# ---------------------------------------------------------------------------
# @file expansion
# ---------------------------------------------------------------------------


_FILE_MENTION_RE = re.compile(r"@([^\s]+)")


def expand_file_mentions(text: str) -> str:
    """Replace `@path` tokens in user input with inlined file contents.

    The original mention is left in place (so the model knows the filename),
    and each successfully read file is appended as a fenced code block after
    the user's message. Binary/missing files are left untouched and reported
    in the console so the user can see what happened.
    """
    mentions = list(_FILE_MENTION_RE.finditer(text))
    if not mentions:
        return text

    file_blocks: list[str] = []
    seen: set[str] = set()

    for m in mentions:
        raw_path = m.group(1)
        if raw_path in seen:
            continue
        seen.add(raw_path)

        path = Path(raw_path).expanduser()
        if not path.is_absolute():
            path = Path.cwd() / path

        if not path.exists() or not path.is_file():
            console.print(f"[yellow]@ expansion skipped:[/] [dim]{raw_path} not found[/]")
            continue

        try:
            content = path.read_text()
        except UnicodeDecodeError:
            console.print(f"[yellow]@ expansion skipped:[/] [dim]{raw_path} is binary[/]")
            continue
        except Exception as e:
            console.print(f"[yellow]@ expansion skipped:[/] [dim]{raw_path}: {e}[/]")
            continue

        truncated = ""
        if len(content) > MAX_FILE_EXPAND_CHARS:
            omitted = len(content) - MAX_FILE_EXPAND_CHARS
            content = content[:MAX_FILE_EXPAND_CHARS]
            truncated = f"\n[...truncated, {omitted} more chars...]"

        lang = path.suffix.lstrip(".") or ""
        file_blocks.append(f"\n\n--- {raw_path} ---\n```{lang}\n{content}{truncated}\n```")
        console.print(
            f"[green]@[/] [bold]{raw_path}[/] [dim]({len(content):,} chars)[/]"
        )

    if not file_blocks:
        return text
    return text + "".join(file_blocks)


# ---------------------------------------------------------------------------
# Readline tab completion + persistent history
# ---------------------------------------------------------------------------


def _file_path_completions(prefix: str) -> list[str]:
    """Return filesystem completions for an `@path` prefix."""
    base = Path(prefix).expanduser() if prefix else Path.cwd()
    if prefix and not prefix.endswith("/"):
        parent = base.parent if str(base.parent) else Path.cwd()
        stem = base.name
    else:
        parent = base
        stem = ""
    if not parent.is_dir():
        return []
    try:
        out = []
        for entry in sorted(parent.iterdir()):
            if not entry.name.startswith(stem):
                continue
            shown = str(parent / entry.name)
            if entry.is_dir():
                shown += "/"
            out.append(f"@{shown}")
        return out
    except PermissionError:
        return []


def _completer(text: str, state: int):
    """Readline completer dispatched on line context."""
    line = readline.get_line_buffer()
    stripped = line.lstrip()

    # @file path completion anywhere in the line
    if text.startswith("@"):
        matches = _file_path_completions(text[1:])
    # /command completion (only the first word)
    elif stripped.startswith("/") and " " not in stripped:
        cmds = [c for c, _ in HELP_ROWS]
        matches = [c for c in cmds if c.startswith(text)]
    # /model <partial> -> installed model names
    elif stripped.startswith("/model "):
        try:
            names = [m["name"] for m in list_installed_models()]
            matches = [n for n in names if n.startswith(text)]
        except Exception:
            matches = []
    # /load <partial> -> session stems
    elif stripped.startswith("/load "):
        if SESSIONS_DIR.exists():
            stems = sorted(f.stem for f in SESSIONS_DIR.glob("*.json"))
            matches = [s for s in stems if s.startswith(text)]
        else:
            matches = []
    else:
        matches = []

    try:
        return matches[state]
    except IndexError:
        return None


def setup_readline() -> None:
    """Enable persistent history + tab completion. Called once at startup."""
    try:
        readline.read_history_file(HISTORY_FILE)
    except FileNotFoundError:
        pass
    except Exception:
        pass
    readline.set_history_length(2000)
    atexit.register(_save_history)

    # By default readline treats '/' and a bunch of other chars as word
    # delimiters, which breaks path and slash-command completion. Restrict to
    # whitespace only.
    readline.set_completer_delims(" \t\n")
    readline.set_completer(_completer)
    readline.parse_and_bind("tab: complete")


def _save_history() -> None:
    try:
        readline.write_history_file(HISTORY_FILE)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Input
# ---------------------------------------------------------------------------


def read_user_input() -> str | None:
    """Read one user input. Supports multi-line via triple-quote delimiters.

    Returns None on EOF/Ctrl-C (caller should exit).
    """
    try:
        first = Prompt.ask("[bold cyan]you[/]")
    except (EOFError, KeyboardInterrupt):
        console.print()
        return None

    stripped = first.strip()
    if stripped != '"""':
        return first.strip()

    # Multi-line mode: read until a lone """.
    console.print('[dim](multi-line mode — end with """ on its own line)[/]')
    lines: list[str] = []
    while True:
        try:
            line = input("... ")
        except (EOFError, KeyboardInterrupt):
            console.print()
            return None
        if line.strip() == '"""':
            break
        lines.append(line)
    return "\n".join(lines).strip()


# ---------------------------------------------------------------------------
# Command dispatch
# ---------------------------------------------------------------------------


def handle_command(raw: str, state: ChatState) -> bool:
    """Handle a /command. Returns True if the main loop should continue
    (i.e., not run an agent turn)."""
    parts = raw.split()
    cmd = parts[0]
    args = parts[1:]

    if cmd in ("/exit", "/quit"):
        raise SystemExit(0)

    if cmd == "/help":
        print_help()
        return True

    if cmd == "/reset":
        state.reset_history()
        console.print("[dim](history cleared)[/]\n")
        return True

    if cmd == "/reload":
        state.reload_system()
        console.print("[dim](system prompt reloaded, history cleared)[/]\n")
        return True

    if cmd == "/system":
        console.print(
            Panel(
                Markdown(state.system),
                title="[bold]system prompt[/]",
                border_style="yellow",
                padding=(0, 1),
            )
        )
        console.print()
        return True

    if cmd == "/model":
        if not args:
            print_model_list(state.model)
            return True
        target = resolve_model_name(args[0])
        if target is None:
            return True
        keep = len(args) > 1 and args[1] == "keep"
        state.model = target
        if not keep:
            state.reset_history()
            console.print(f"[green]switched to[/] [bold]{target}[/] [dim](history cleared)[/]\n")
        else:
            console.print(f"[green]switched to[/] [bold]{target}[/] [dim](history kept)[/]\n")
        return True

    if cmd == "/tools":
        if not args:
            print_tools()
            return True
        arg = args[0].lower()
        if arg in ("on", "enable", "yes"):
            state.tools_enabled = True
            console.print("[green]tools enabled[/]\n")
        elif arg in ("off", "disable", "no"):
            state.tools_enabled = False
            console.print("[yellow]tools disabled[/]\n")
        else:
            console.print(f"[red]unknown /tools arg:[/] {arg} (try on|off)\n")
        return True

    if cmd == "/retry":
        if not retry_last(state):
            console.print("[dim](nothing to retry)[/]\n")
            return True
        wall, calls = agent_turn(state)
        console.print(format_timing_suffix(state, wall, calls))
        console.print()
        return True

    if cmd == "/save":
        name = args[0] if args else None
        save_session(state, name)
        return True

    if cmd == "/load":
        if not args:
            console.print("[red]usage:[/] /load <name>\n")
            return True
        load_session(state, args[0])
        return True

    if cmd == "/sessions":
        list_sessions()
        return True

    if cmd == "/history":
        print_history(state)
        return True

    console.print(f"[red]unknown command:[/] {cmd} (try /help)\n")
    return True


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------


def format_timing_suffix(state: ChatState, wall: float, calls: int) -> str:
    """Build the dim status line shown after each agent turn."""
    parts: list[str] = [f"{wall:.1f}s"]
    if state.last_tok_per_sec > 0:
        parts.append(f"{state.last_tok_per_sec:.0f} tok/s")

    # Context meter. Falls back silently if we couldn't read the model's
    # context length. The inner color tag is composed with the outer [dim]
    # wrapper by rich, so the meter "pops" against the surrounding stats.
    ctx_max = get_context_length(state.model)
    ctx_used = state.last_prompt_tokens + state.last_eval_tokens
    if ctx_max > 0 and ctx_used > 0:
        pct = ctx_used / ctx_max * 100
        if pct >= 80:
            color = "red"
        elif pct >= 50:
            color = "yellow"
        else:
            color = "green"
        parts.append(
            f"ctx [{color}]{ctx_used:,}/{ctx_max:,} ({pct:.1f}%)[/{color}]"
        )

    if calls:
        parts.append(f"{calls} tool call{'s' if calls != 1 else ''}")

    return "[dim]" + " · ".join(parts) + "[/dim]"


def run_one_turn(state: ChatState, user_input: str) -> None:
    """Run a single user turn (expand @file, agent loop, timing line)."""
    expanded = expand_file_mentions(user_input)
    state.messages.append({"role": "user", "content": expanded})
    wall, calls = agent_turn(state)
    console.print(format_timing_suffix(state, wall, calls))
    console.print()


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="gemma-chat",
        description="CLI chatbot backed by a local Ollama model (with tools).",
    )
    parser.add_argument(
        "query",
        nargs="*",
        help="Optional one-shot query. If provided, run it and exit.",
    )
    parser.add_argument(
        "-m", "--model",
        default=DEFAULT_MODEL,
        help=f"Ollama model name (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--no-tools",
        action="store_true",
        help="Start with tool access disabled.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv if argv is not None else sys.argv[1:])

    state = ChatState(model=args.model, system=load_system_prompt())
    if args.no_tools:
        state.tools_enabled = False

    # One-shot mode: run the query and exit. No banner, no readline setup.
    if args.query:
        query = " ".join(args.query)
        run_one_turn(state, query)
        return 0

    setup_readline()
    print_banner(state)

    while True:
        user_input = read_user_input()
        if user_input is None:
            return 0
        if not user_input:
            continue

        if user_input.startswith("/"):
            try:
                handle_command(user_input, state)
            except SystemExit:
                return 0
            continue

        run_one_turn(state, user_input)


if __name__ == "__main__":
    sys.exit(main())
