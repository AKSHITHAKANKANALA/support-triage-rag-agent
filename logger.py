"""
logger.py
Implements the AGENTS.md spec for chat transcript logging.
- Log lives at $HOME/hackerrank_orchestrate/log.txt (or %USERPROFILE% on Windows)
- Append-only, UTF-8, '\n' line endings
- Records ONBOARDING, SESSION START, and per-turn entries
"""
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional


CHALLENGE_END = datetime(2026, 5, 2, 11, 0, 0,
                          tzinfo=timezone(__import__("datetime").timedelta(hours=5, minutes=30)))


def get_log_path() -> Path:
    """Return the cross-platform log file path per AGENTS.md §2."""
    home = Path.home()
    log_dir = home / "hackerrank_orchestrate"
    log_dir.mkdir(parents=True, exist_ok=True)
    return log_dir / "log.txt"


def now_iso() -> str:
    """Local time with timezone, ISO 8601."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def time_remaining_str() -> str:
    delta = CHALLENGE_END - datetime.now(timezone.utc)
    if delta.total_seconds() < 0:
        return "challenge ended"
    days = delta.days
    hours, rem = divmod(delta.seconds, 3600)
    mins = rem // 60
    return f"{days}d {hours}h {mins}m"


def redact_secrets(text: str) -> str:
    """Replace common API key shapes with [REDACTED]."""
    if not text:
        return text
    # Anthropic / OpenAI / generic sk- keys
    text = re.sub(r"sk-[A-Za-z0-9_\-]{20,}", "[REDACTED]", text)
    # Bearer tokens
    text = re.sub(r"Bearer\s+[A-Za-z0-9._\-]{20,}", "Bearer [REDACTED]", text)
    return text


def has_agreement(repo_root: str) -> bool:
    """Check if AGREEMENT RECORDED exists for this repo root."""
    path = get_log_path()
    if not path.exists():
        return False
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("AGREEMENT RECORDED:"):
                    recorded = line.split(":", 1)[1].strip()
                    if Path(recorded) == Path(repo_root).resolve():
                        return True
    except Exception:
        return False
    return False


def append(text: str) -> None:
    path = get_log_path()
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(text)
        if not text.endswith("\n"):
            f.write("\n")


def log_onboarding(repo_root: str, agent_name: str = "claude-code",
                   language: str = "py") -> None:
    block = (
        f"\n## [{now_iso()}] ONBOARDING COMPLETE\n\n"
        f"AGREEMENT RECORDED: {Path(repo_root).resolve()}\n"
        f"Agent: {agent_name}\n"
        f"Language: {language}\n"
        f"System Time: {now_iso()}\n"
        f"Time Remaining: {time_remaining_str()} until 2026-05-02T11:00:00+05:30\n"
    )
    append(block)


def log_session_start(repo_root: str, agent_name: str = "claude-code",
                      language: str = "py", branch: str = "unknown") -> None:
    block = (
        f"\n## [{now_iso()}] SESSION START\n\n"
        f"Agent: {agent_name}\n"
        f"Repo Root: {Path(repo_root).resolve()}\n"
        f"Branch: {branch}\n"
        f"Worktree: main\n"
        f"Parent Agent: none\n"
        f"Language: {language}\n"
        f"Time Remaining: {time_remaining_str()}\n"
    )
    append(block)


def log_turn(title: str, user_prompt: str, response_summary: str,
             actions: list, repo_root: str,
             agent_name: str = "claude-code", branch: str = "unknown") -> None:
    """Per-turn entry per §5.2. Used by the agent to log each ticket processed."""
    title = title[:80]
    user_prompt = redact_secrets(user_prompt or "")
    actions_str = "\n".join(f"* {a}" for a in (actions or [])) or "* (none)"
    block = (
        f"\n## [{now_iso()}] {title}\n\n"
        f"User Prompt (verbatim, secrets redacted):\n{user_prompt}\n\n"
        f"Agent Response Summary:\n{response_summary}\n\n"
        f"Actions:\n{actions_str}\n\n"
        f"Context:\n"
        f"tool={agent_name}\n"
        f"branch={branch}\n"
        f"repo_root={Path(repo_root).resolve()}\n"
        f"worktree=main\n"
        f"parent_agent=none\n"
    )
    append(block)
