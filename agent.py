"""
Консольный ассистент: OpenAI Chat Completions или Claude Sonnet 4.5 с extended thinking
через ProxyAPI; отдельная история на режим; переключение в консоли.
"""

from __future__ import annotations

import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from anthropic import Anthropic
from anthropic.types import Message
from dotenv import load_dotenv
from openai import OpenAI

# ProxyAPI
PROXYAPI_OPENAI_BASE = "https://api.proxyapi.ru/openai/v1"
PROXYAPI_ANTHROPIC_BASE = "https://api.proxyapi.ru/anthropic"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
DEFAULT_CLAUDE_MODEL = "claude-sonnet-4-5"

HISTORY_OPENAI = Path(__file__).resolve().parent / "chat_history.json"
HISTORY_CLAUDE = Path(__file__).resolve().parent / "chat_history_claude.json"

DEFAULT_SYSTEM_TEXT = (
    "Ты полезный текстовый ассистент. Отвечай кратко и по делу."
)

Mode = Literal["openai", "claude"]

EXIT_COMMANDS = frozenset(
    {
        "exit",
        "quit",
        "q",
        "выход",
        "выйти",
        "стоп",
    }
)


@dataclass
class ClaudeTurnResult:
    """Ответ Claude: видимый текст, блоки для истории и метрики."""

    reply_text: str
    assistant_content: list[dict[str, Any]]
    usage_display: str


def get_api_key() -> str:
    load_dotenv()
    key = os.getenv("OPENAI_API_KEY") or os.getenv("api_key")
    if not key:
        raise RuntimeError(
            "Укажите ключ в .env: OPENAI_API_KEY или api_key=..."
        )
    return key


def make_openai_client() -> OpenAI:
    return OpenAI(
        api_key=get_api_key(),
        base_url=PROXYAPI_OPENAI_BASE,
    )


def make_anthropic_client() -> Anthropic:
    return Anthropic(
        api_key=get_api_key(),
        base_url=PROXYAPI_ANTHROPIC_BASE,
    )


def load_openai_history(path: Path = HISTORY_OPENAI) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    try:
        raw = path.read_text(encoding="utf-8")
        data = json.loads(raw)
    except (json.JSONDecodeError, OSError):
        return []
    if not isinstance(data, list):
        return []
    out: list[dict[str, Any]] = []
    for item in data:
        if (
            isinstance(item, dict)
            and item.get("role") in ("system", "user", "assistant")
            and isinstance(item.get("content"), str)
        ):
            out.append({"role": item["role"], "content": item["content"]})
    return out


def save_openai_history(
    messages: list[dict[str, Any]],
    path: Path = HISTORY_OPENAI,
) -> None:
    path.write_text(
        json.dumps(messages, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def load_claude_history(path: Path = HISTORY_CLAUDE) -> tuple[str, list[dict[str, Any]]]:
    """Системный промпт + сообщения (assistant с полным content для thinking)."""
    if not path.is_file():
        return "", []
    try:
        raw = path.read_text(encoding="utf-8")
        data = json.loads(raw)
    except (json.JSONDecodeError, OSError):
        return "", []
    if isinstance(data, dict) and "messages" in data:
        system = data.get("system") if isinstance(data.get("system"), str) else ""
        msgs = data["messages"]
    elif isinstance(data, list):
        system = ""
        msgs = data
    else:
        return "", []
    if not isinstance(msgs, list):
        return system, []
    out: list[dict[str, Any]] = []
    for item in msgs:
        if not isinstance(item, dict) or item.get("role") not in ("user", "assistant"):
            continue
        role = item["role"]
        content = item.get("content")
        if role == "user" and isinstance(content, str):
            out.append({"role": "user", "content": content})
        elif role == "assistant" and isinstance(content, list):
            out.append({"role": "assistant", "content": content})
        elif role == "assistant" and isinstance(content, str):
            out.append({"role": "assistant", "content": content})
    return system, out


def save_claude_history(
    system: str,
    messages: list[dict[str, Any]],
    path: Path = HISTORY_CLAUDE,
) -> None:
    payload = {"system": system, "messages": messages}
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def prepare_openai_session(history_path: Path | None = None) -> list[dict[str, Any]]:
    messages = load_openai_history(history_path or HISTORY_OPENAI)
    if not any(m.get("role") == "system" for m in messages):
        messages.insert(
            0,
            {"role": "system", "content": DEFAULT_SYSTEM_TEXT},
        )
    return messages


def prepare_claude_session(history_path: Path | None = None) -> tuple[str, list[dict[str, Any]]]:
    system, messages = load_claude_history(history_path or HISTORY_CLAUDE)
    if not system:
        system = DEFAULT_SYSTEM_TEXT
    return system, messages


def chat_completion_openai(
    client: OpenAI,
    messages: list[dict[str, Any]],
    model: str | None = None,
) -> str:
    model = model or os.getenv("CHAT_MODEL", DEFAULT_OPENAI_MODEL)
    response = client.chat.completions.create(
        model=model,
        messages=messages,
    )
    choice = response.choices[0].message
    text = choice.content
    if text is None:
        return ""
    return text


def _blocks_to_jsonable(blocks: list[Any]) -> list[dict[str, Any]]:
    return [b.model_dump(mode="json") for b in blocks]


def _format_usage(message: Message) -> str:
    u = message.usage
    lines = [
        f"input_tokens: {u.input_tokens}",
        f"output_tokens: {u.output_tokens}",
    ]
    if u.cache_read_input_tokens is not None:
        lines.append(f"cache_read_input_tokens: {u.cache_read_input_tokens}")
    if u.cache_creation_input_tokens is not None:
        lines.append(f"cache_creation_input_tokens: {u.cache_creation_input_tokens}")
    extra = u.model_dump(mode="json", exclude_none=True)
    for k in ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"):
        extra.pop(k, None)
    if extra:
        lines.append(f"дополнительно: {json.dumps(extra, ensure_ascii=False)}")
    return "\n".join(lines)


def _extract_text_and_thinking_display(content: list[Any]) -> tuple[str, str]:
    """Текст ответа и блок для вывода reasoning (thinking / redacted)."""
    text_parts: list[str] = []
    reasoning_parts: list[str] = []
    for block in content:
        btype = getattr(block, "type", None)
        if btype == "text":
            text_parts.append(getattr(block, "text", "") or "")
        elif btype == "thinking":
            t = getattr(block, "thinking", "") or ""
            reasoning_parts.append(t)
        elif btype == "redacted_thinking":
            reasoning_parts.append(
                f"[redacted_thinking: {getattr(block, 'data', '')[:80]}…]"
            )
    return "\n".join(text_parts).strip(), "\n\n".join(reasoning_parts).strip()


def claude_messages_with_thinking(
    client: Anthropic,
    *,
    system: str,
    messages: list[dict[str, Any]],
    model: str | None = None,
    thinking_budget: int | None = None,
    max_tokens: int | None = None,
) -> ClaudeTurnResult:
    """
    Messages API + extended thinking. Возвращает текст, content для истории и usage.
    """
    model = model or os.getenv("CLAUDE_MODEL", DEFAULT_CLAUDE_MODEL)
    budget = thinking_budget or int(os.getenv("THINKING_BUDGET_TOKENS", "10000"))
    if max_tokens is None:
        max_tokens = int(os.getenv("CLAUDE_MAX_TOKENS", str(max(budget + 4096, 16384))))
    if max_tokens <= budget:
        max_tokens = budget + 4096

    response = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        system=system or "Ты полезный ассистент.",
        messages=messages,
        thinking={"type": "enabled", "budget_tokens": budget},
    )

    reply_text, reasoning_text = _extract_text_and_thinking_display(list(response.content))
    assistant_content = _blocks_to_jsonable(list(response.content))

    usage_lines = [_format_usage(response)]
    if reasoning_text:
        usage_lines.insert(0, f"reasoning_chars (суммарно): {len(reasoning_text)}")

    return ClaudeTurnResult(
        reply_text=reply_text,
        assistant_content=assistant_content,
        usage_display="\n".join(usage_lines),
    )


def append_exchange(
    messages: list[dict[str, Any]],
    user_text: str,
    assistant_text: str,
) -> None:
    messages.append({"role": "user", "content": user_text})
    messages.append({"role": "assistant", "content": assistant_text})


def is_exit_command(text: str) -> bool:
    t = text.strip().lower()
    return t in EXIT_COMMANDS


_MODE_RE_SLASH = re.compile(
    r"^/(?:mode|режим)\s*(openai|gpt|1|claude|anthropic|2)?\s*$",
    re.IGNORECASE,
)
_MODE_RE_PLAIN = re.compile(
    r"^(?:mode|режим)\s+(openai|gpt|1|claude|anthropic|2)\s*$",
    re.IGNORECASE,
)


def _mode_arg_to_target(arg: str) -> Mode:
    a = arg.lower()
    if a in ("openai", "gpt", "1"):
        return "openai"
    if a in ("claude", "anthropic", "2"):
        return "claude"
    raise ValueError(arg)


def try_parse_mode_switch(line: str) -> Mode | Literal["help"] | None:
    """
    None — не команда режима.
    Mode — переключить.
    'help' — вывести подсказку.

    Принимается и слэш-команда (/mode claude), и без слэша (mode claude).
    """
    s = line.strip()
    if s in ("/1", "/2"):
        return "openai" if s == "/1" else "claude"

    if re.match(r"^(?:/)(?:mode|режим)\s*$", s, re.IGNORECASE) or re.match(
        r"^(?:mode|режим)\s*$", s, re.IGNORECASE
    ):
        return "help"

    m = _MODE_RE_SLASH.match(s)
    if m:
        arg = m.group(1)
        if not arg:
            return "help"
        return _mode_arg_to_target(arg)

    m = _MODE_RE_PLAIN.match(s)
    if m:
        return _mode_arg_to_target(m.group(1))

    return None


def print_mode_help(current: Mode) -> None:
    print(
        f"Текущий режим: {current}. "
        "Переключение: введите /mode claude или просто mode claude (то же для openai); "
        "коротко: /1 или /2. Выход: exit, quit, выход, q.\n"
    )


def run_console() -> None:
    openai_client = make_openai_client()
    anthropic_client = make_anthropic_client()

    mode: Mode = "openai"
    openai_messages = prepare_openai_session()
    claude_system, claude_messages = prepare_claude_session()

    print_mode_help(mode)

    while True:
        try:
            prompt = f"Вы [{'openai' if mode == 'openai' else 'claude'}]: "
            user_input = input(prompt).strip()
        except (EOFError, KeyboardInterrupt):
            print("\nВыход.")
            sys.exit(0)

        if not user_input:
            continue

        parsed = try_parse_mode_switch(user_input)
        if parsed == "help":
            print_mode_help(mode)
            continue
        if parsed in ("openai", "claude"):
            mode = parsed
            if mode == "openai":
                openai_messages = prepare_openai_session()
            else:
                claude_system, claude_messages = prepare_claude_session()
            print(f"Режим: {mode} (история перезагружена с диска)\n")
            continue

        if is_exit_command(user_input):
            print("До свидания.")
            break

        if mode == "openai":
            openai_messages.append({"role": "user", "content": user_input})
            try:
                reply = chat_completion_openai(openai_client, openai_messages)
            except Exception as e:
                openai_messages.pop()
                print(f"Ошибка API: {e}")
                continue
            openai_messages.append({"role": "assistant", "content": reply})
            save_openai_history(openai_messages)
            print(f"Ассистент: {reply}\n")
        else:
            claude_messages.append({"role": "user", "content": user_input})
            try:
                turn = claude_messages_with_thinking(
                    anthropic_client,
                    system=claude_system,
                    messages=claude_messages,
                )
            except Exception as e:
                claude_messages.pop()
                print(f"Ошибка API: {e}")
                continue

            claude_messages.append(
                {"role": "assistant", "content": turn.assistant_content}
            )
            save_claude_history(claude_system, claude_messages)

            reasoning_lines: list[str] = []
            for block in turn.assistant_content:
                if block.get("type") == "thinking":
                    reasoning_lines.append(block.get("thinking") or "")
                elif block.get("type") == "redacted_thinking":
                    reasoning_lines.append(
                        f"[redacted_thinking: {str(block.get('data', ''))[:80]}…]"
                    )
            reasoning_print = "\n\n".join(x for x in reasoning_lines if x).strip()

            if reasoning_print:
                print("\n--- reasoning (thinking) ---\n")
                print(reasoning_print)
            print("\n--- ответ ---\n")
            print(turn.reply_text)
            print("\n--- метрики (usage + reasoning) ---\n")
            print(turn.usage_display)
            print()


if __name__ == "__main__":
    run_console()
