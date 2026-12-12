"""Claude through the Claude Code CLI (``claude -p``) on the user's own login: one conversation per episode.

The CLI runs with no tools, no MCP servers, no skills or project memory
(``--safe-mode``), our own system prompt and an empty temporary working
folder, so the model sees only the messages sent here. Messages go in and
replies come out as JSON lines (``--input-format/--output-format
stream-json``): one process serves a whole episode and the conversation stays
in the model's context (and in its prompt cache).

Checked 2026-11-26 against Claude Code 2.1.330 (the copy bundled with the
Claude desktop app): every flag used here is in its ``--help``; its result
message schema says ``total_cost_usd`` and ``modelUsage`` are running totals
over the conversation ("read the latest result rather than summing") and
``usage`` is this turn's main loop only. So a reply's tokens and cost are the
increase of the running totals. First real runs 2026-11-27. Images: a user
message may carry base64 PNG ``image`` blocks before its text; checked
2026-11-27 with the real CLI (one 96 px test image, read correctly).
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import queue
import re
import shutil
import subprocess
import tempfile
import threading
import time
from typing import Any, Optional

CLI_ENV = "CLAUDE_CLI"
DEFAULT_MODEL = "claude-sonnet-5-5"
DEFAULT_EFFORT = "low"
EFFORTS = ("low", "medium", "high")
REPLY_TIMEOUT_S = 240.0
START_TIMEOUT_S = 60.0
RETRIES = 2  # resend after a transient API error (overloaded, 5xx)
RETRY_WAIT_S = (5.0, 20.0)
# Errors that stop the run (no point in the next episode).
_FATAL_PATTERNS = (
    ("not logged in", "the Claude CLI is not logged in: run `claude auth login` once (see the README)"),
    ("please run /login", "the Claude CLI is not logged in: run `claude auth login` once (see the README)"),
    ("usage limit", "the Claude usage limit was reached; try again after it resets"),
    ("limit reached", "the Claude usage limit was reached; try again after it resets"),
    ("invalid api key", "the Claude CLI has no valid login: run `claude auth login`"),
    ("credit balance", "the Claude account has no credit"),
)
_TRANSIENT_PATTERNS = ("overloaded", "529", "500", "502", "503", "504", "timeout", "connection", "econnreset")


class LlmUnavailable(RuntimeError):
    """The model cannot be used now (CLI missing, not logged in, usage limit): stop collecting."""


class LlmTurnFailed(RuntimeError):
    """One reply could not be obtained (after retries); the episode ends, the run may go on."""


@dataclass
class Reply:
    text: str
    duration_s: float = 0.0
    usage: dict[str, int] = field(default_factory=dict)  # this reply's input / output / cache read / write tokens
    cost_usd: float = 0.0  # what this reply's tokens would cost on the API (a Pro login is not billed per token)
    model: str = ""
    attempts: int = 1
    raw: dict[str, Any] = field(default_factory=dict)  # the CLI's own numbers, kept with the conversation


def _version_key(path: Path) -> tuple[int, ...]:
    for part in reversed(path.parts):
        if re.fullmatch(r"\d+(\.\d+)+", part):
            return tuple(int(v) for v in part.split("."))
    return (0,)


def find_claude_cli(explicit: Optional[str] = None) -> Optional[Path]:
    """``explicit``, then ``$CLAUDE_CLI``, then ``claude`` on PATH, then the desktop app's bundled CLI (newest)."""

    for candidate in (explicit, os.environ.get(CLI_ENV)):
        if candidate:
            path = Path(candidate)
            return path if path.is_file() else None
    for name in ("claude", "claude.exe", "claude.cmd"):
        found = shutil.which(name)
        if found:
            return Path(found)
    local = os.environ.get("LOCALAPPDATA")
    if local:
        bundled = sorted(Path(local).glob("Claude-Data/claude_*/claude-code/*/*/claude.exe"), key=_version_key)
        if bundled:
            return bundled[-1]
    return None


def classify_error(text: str) -> tuple[str, str]:
    """("fatal" | "transient" | "other", message) for an error result's text."""

    low = str(text).lower()
    for pattern, message in _FATAL_PATTERNS:
        if pattern in low:
            return "fatal", message
    if any(pattern in low for pattern in _TRANSIENT_PATTERNS):
        return "transient", str(text)
    return "other", str(text)


def usage_of(result: dict[str, Any]) -> dict[str, int]:
    """The result's ``usage``: this turn only, main loop only (the CLI's own description)."""

    usage = result.get("usage") or {}
    return {
        "input_tokens": int(usage.get("input_tokens") or 0),
        "output_tokens": int(usage.get("output_tokens") or 0),
        "cache_read_tokens": int(usage.get("cache_read_input_tokens") or 0),
        "cache_write_tokens": int(usage.get("cache_creation_input_tokens") or 0),
    }


MODEL_USAGE_KEYS = {"input_tokens": "inputTokens", "output_tokens": "outputTokens",
                    "cache_read_tokens": "cacheReadInputTokens", "cache_write_tokens": "cacheCreationInputTokens"}


def model_usage_totals(model_usage: Any) -> Optional[dict[str, int]]:
    """Tokens of every model call so far in the conversation (``modelUsage`` is a running total per model)."""

    if not isinstance(model_usage, dict) or not model_usage:
        return None
    totals = {key: 0 for key in MODEL_USAGE_KEYS}
    for entry in model_usage.values():
        if isinstance(entry, dict):
            for key, source in MODEL_USAGE_KEYS.items():
                totals[key] += int(entry.get(source) or 0)
    return totals


class ClaudeSession:
    """One conversation: ``ask(text)`` sends a user message and returns the model's reply.

    The process starts on the first ``ask`` and ends with ``close`` (or when the
    object is collected). Thread-safe enough for one caller at a time; ``close``
    may be called from another thread to abort a pending ``ask``.
    """

    name = "claude"

    def __init__(self, cli: Path, *, model: str = DEFAULT_MODEL, system_prompt: str, effort: str = DEFAULT_EFFORT,
                 timeout_s: float = REPLY_TIMEOUT_S) -> None:
        if effort not in EFFORTS:
            raise ValueError("effort must be one of {}".format(", ".join(EFFORTS)))
        self.cli, self.model, self.effort = Path(cli), str(model), effort
        self.system_prompt = str(system_prompt)
        self.timeout_s = float(timeout_s)
        self.resolved_model = ""
        self.session_id = ""
        self._process: Optional[subprocess.Popen] = None
        self._lines: "queue.Queue[Optional[str]]" = queue.Queue()
        self._stderr: list[str] = []
        self._workdir: Optional[str] = None
        self._closed = False
        # The CLI reports the conversation's running totals (total_cost_usd, modelUsage); a reply is the increase.
        self._cost_total = 0.0
        self._usage_total: dict[str, int] = {key: 0 for key in MODEL_USAGE_KEYS}

    # ------------------------------------------------------------- process
    def command(self) -> list[str]:
        return [
            str(self.cli), "-p", "--input-format", "stream-json", "--output-format", "stream-json", "--verbose",
            "--model", self.model, "--effort", self.effort, "--system-prompt", self.system_prompt,
            "--tools", "", "--strict-mcp-config", "--safe-mode", "--disable-slash-commands",
            "--no-session-persistence", "--permission-mode", "dontAsk",
        ]

    def _start(self) -> None:
        if self._process is not None:
            return
        if self._closed:
            raise LlmTurnFailed("the conversation was closed")
        self._workdir = tempfile.mkdtemp(prefix="llm_agent_")  # empty: no project files, no CLAUDE.md
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            self._process = subprocess.Popen(
                self.command(), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                cwd=self._workdir, text=True, encoding="utf-8", errors="replace", bufsize=1, creationflags=flags,
            )
        except OSError as exc:
            raise LlmUnavailable("could not start the Claude CLI {}: {}".format(self.cli, exc)) from exc
        threading.Thread(target=self._pump, args=(self._process.stdout, True), daemon=True).start()
        threading.Thread(target=self._pump, args=(self._process.stderr, False), daemon=True).start()

    def _pump(self, stream: Any, is_stdout: bool) -> None:
        try:
            for line in stream:
                if is_stdout:
                    self._lines.put(line)
                else:
                    self._stderr.append(line.rstrip())
                    del self._stderr[:-20]
        except (OSError, ValueError):
            pass
        finally:
            if is_stdout:
                self._lines.put(None)  # end of output: the process ended

    @staticmethod
    def message_content(text: str, images: Optional[list] = None) -> list:
        """Content blocks: each image (``.png`` bytes, optional ``.name``) after a short caption, then the text."""
        content: list = []
        for image in images or ():
            name = getattr(image, "name", "")
            if name:
                content.append({"type": "text", "text": "[{}]".format(name)})
            content.append({"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                                        "data": base64.b64encode(image.png).decode("ascii")}})
        content.append({"type": "text", "text": str(text)})
        return content

    def _send(self, text: str, images: Optional[list] = None) -> None:
        assert self._process is not None and self._process.stdin is not None
        message = {"type": "user", "message": {"role": "user", "content": self.message_content(text, images)}}
        try:
            self._process.stdin.write(json.dumps(message, ensure_ascii=False) + "\n")
            self._process.stdin.flush()
        except OSError as exc:
            raise LlmTurnFailed("the Claude CLI stopped: {}".format(self._why_stopped(exc))) from exc

    def _why_stopped(self, fallback: Any = "") -> str:
        tail = " | ".join(line for line in self._stderr[-3:] if line)
        return tail or str(fallback) or "no message"

    def _wait_result(self) -> dict[str, Any]:
        deadline = time.monotonic() + self.timeout_s
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise LlmTurnFailed("no reply within {:.0f} s".format(self.timeout_s))
            try:
                line = self._lines.get(timeout=min(remaining, 1.0))
            except queue.Empty:
                if self._closed:
                    raise LlmTurnFailed("the conversation was closed")
                continue
            if line is None:
                raise LlmTurnFailed("the Claude CLI ended: {}".format(self._why_stopped()))
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except ValueError:
                continue
            kind = item.get("type")
            if kind == "system" and item.get("subtype") == "init":
                self.resolved_model = str(item.get("model") or self.resolved_model)
                self.session_id = str(item.get("session_id") or self.session_id)
            elif kind == "result":
                return item

    # ----------------------------------------------------------------- ask
    def ask(self, text: str, snapshot: Any = None, images: Optional[list] = None) -> Reply:
        """Send ``text`` (after ``images``); return the reply (``snapshot`` is for the scripted stand-in)."""

        started = time.monotonic()
        attempts = 0
        while True:
            attempts += 1
            self._start()
            self._send(text, images)
            result = self._wait_result()
            body = str(result.get("result") or "")
            if not result.get("is_error"):
                break
            kind, message = classify_error(body or result.get("subtype", ""))
            if kind == "fatal":
                raise LlmUnavailable(message)
            if kind == "transient" and attempts <= RETRIES:
                time.sleep(RETRY_WAIT_S[min(attempts - 1, len(RETRY_WAIT_S) - 1)])
                if self._process is not None and self._process.poll() is not None:
                    raise LlmTurnFailed("the Claude CLI ended after an API error: {}".format(message))
                continue
            raise LlmTurnFailed("Claude returned an error: {}".format(message[:300]))
        model_usage = result.get("modelUsage") or {}
        if isinstance(model_usage, dict) and model_usage:
            # the model that wrote the reply (a helper model, if any, writes far less)
            self.resolved_model = max(model_usage, key=lambda name: float(
                (model_usage[name] or {}).get("outputTokens") or 0.0))
        total = float(result.get("total_cost_usd") or 0.0)
        cost = total - self._cost_total if total >= self._cost_total else total
        self._cost_total = total
        totals = model_usage_totals(model_usage)
        if totals is not None and all(totals[key] >= self._usage_total[key] for key in totals):
            usage = {key: totals[key] - self._usage_total[key] for key in totals}
            self._usage_total = totals
        else:  # no running totals: this turn's main-loop usage
            usage = usage_of(result)
        raw = {key: result.get(key) for key in ("usage", "modelUsage", "total_cost_usd", "duration_ms",
                                                "duration_api_ms", "num_turns", "session_id")}
        return Reply(text=body, duration_s=time.monotonic() - started, usage=usage, cost_usd=cost,
                     model=self.resolved_model or self.model, attempts=attempts, raw=raw)

    def abort(self) -> None:
        """End the conversation at once (R / Q while the model is thinking): the pending ``ask`` fails."""

        self._closed = True
        process = self._process
        if process is not None and process.poll() is None:
            try:
                process.kill()
            except OSError:
                pass
        self.close()

    def close(self) -> None:
        self._closed = True
        process, self._process = self._process, None
        if process is not None:
            try:
                if process.stdin is not None:
                    process.stdin.close()
            except OSError:
                pass
            try:
                process.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                process.kill()
                try:
                    process.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    pass
        if self._workdir is not None:
            shutil.rmtree(self._workdir, ignore_errors=True)
            self._workdir = None

    def describe(self) -> dict[str, Any]:
        return {"backend": "claude-cli", "cli": str(self.cli), "model_requested": self.model,
                "model": self.resolved_model, "effort": self.effort, "tools": "none",
                "flags": ["--safe-mode", "--strict-mcp-config", "--disable-slash-commands", "--no-session-persistence"]}


def cli_version(cli: Path) -> str:
    try:
        out = subprocess.run([str(cli), "--version"], capture_output=True, text=True, timeout=30,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return out.stdout.strip() or out.stderr.strip()
    except (OSError, subprocess.SubprocessError) as exc:
        return "unknown ({})".format(exc)


def login_status(cli: Path) -> dict[str, Any]:
    """``claude auth status`` as a dict (``loggedIn`` etc.); the e-mail is dropped."""

    try:
        out = subprocess.run([str(cli), "auth", "status"], capture_output=True, text=True, timeout=30,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        status = json.loads(out.stdout or "{}")
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        return {"loggedIn": False, "error": str(exc)}
    status.pop("email", None)
    return status
