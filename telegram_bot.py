"""
Telegram-бот: два режима (OpenAI / Claude с thinking на стороне API), история на пользователя.
Ответы подписаны моделью; размышления Claude в чат не выводятся.
Запуск: python telegram_bot.py
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from pathlib import Path

from dotenv import load_dotenv
from telegram import KeyboardButton, ReplyKeyboardMarkup, Update
from telegram.constants import ChatAction
from telegram.ext import (
    Application,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from agent import (
    Mode,
    chat_completion_openai,
    claude_messages_with_thinking,
    make_anthropic_client,
    make_openai_client,
    prepare_claude_session,
    prepare_openai_session,
    save_claude_history,
    save_openai_history,
    try_parse_mode_switch,
)

load_dotenv()

logging.basicConfig(
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

BOT_DATA = Path(__file__).resolve().parent / "data" / "telegram"
TELEGRAM_MAX_MESSAGE = 4096

# Тексты кнопок нижней клавиатуры (нажатие = смена режима)
KB_OPENAI = "🟢 OpenAI"
KB_CLAUDE = "🟣 Claude Sonnet"

LABEL_OPENAI = "🟢 OpenAI · GPT (чат)"
LABEL_CLAUDE = "🟣 Claude Sonnet · thinking (скрыт)"


def get_bot_token() -> str:
    token = os.getenv("TELEGRAM_BOT_TOKEN") or os.getenv("telegram_token")
    if not token:
        raise RuntimeError(
            "Укажите TELEGRAM_BOT_TOKEN или telegram_token в .env"
        )
    return token


def user_dir(chat_id: int) -> Path:
    d = BOT_DATA / str(chat_id)
    d.mkdir(parents=True, exist_ok=True)
    return d


def paths_for_chat(chat_id: int) -> tuple[Path, Path, Path]:
    base = user_dir(chat_id)
    return base / "openai.json", base / "claude.json", base / "mode.json"


def load_user_mode(chat_id: int) -> Mode:
    _, _, mode_path = paths_for_chat(chat_id)
    if not mode_path.is_file():
        return "openai"
    try:
        raw = mode_path.read_text(encoding="utf-8")
        data = json.loads(raw)
        m = data.get("mode") if isinstance(data, dict) else None
        if m in ("openai", "claude"):
            return m
    except (json.JSONDecodeError, OSError):
        pass
    return "openai"


def save_user_mode(chat_id: int, mode: Mode) -> None:
    _, _, mode_path = paths_for_chat(chat_id)
    mode_path.write_text(
        json.dumps({"mode": mode}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def split_telegram_text(text: str, limit: int = TELEGRAM_MAX_MESSAGE) -> list[str]:
    if len(text) <= limit:
        return [text] if text else []
    parts: list[str] = []
    rest = text
    while rest:
        parts.append(rest[:limit])
        rest = rest[limit:]
    return parts


async def send_long_reply(
    update: Update,
    text: str,
    *,
    reply_to: int | None = None,
) -> None:
    if not text:
        return
    chat_id = update.effective_chat.id if update.effective_chat else None
    if chat_id is None:
        return
    chunks = split_telegram_text(text)
    for i, chunk in enumerate(chunks):
        kwargs: dict = {"chat_id": chat_id, "text": chunk}
        if reply_to is not None and i == 0:
            kwargs["reply_to_message_id"] = reply_to
        if i == len(chunks) - 1:
            kwargs["reply_markup"] = mode_reply_keyboard()
        await update.get_bot().send_message(**kwargs)


def mode_reply_keyboard() -> ReplyKeyboardMarkup:
    """Клавиатура внизу экрана — не привязана к конкретному сообщению."""
    return ReplyKeyboardMarkup(
        [[KeyboardButton(KB_OPENAI), KeyboardButton(KB_CLAUDE)]],
        resize_keyboard=True,
        is_persistent=True,
    )


def header_for_mode(mode: Mode) -> str:
    return LABEL_OPENAI if mode == "openai" else LABEL_CLAUDE


def format_bot_answer(mode: Mode, body: str) -> str:
    return f"{header_for_mode(mode)}\n\n{body}"


async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    chat_id = update.effective_chat.id
    load_user_mode(chat_id)
    await update.message.reply_text(
        "Привет! Двухрежимный ассистент через ProxyAPI.\n\n"
        "• Пиши сообщения — ответ в текущем режиме.\n"
        "• Режим: две кнопки всегда внизу экрана, либо /openai, /claude, /mode …\n"
        "• Текстом без слэша: mode claude (как в консоли).\n"
        "• /help — справка, /clear — сброс истории в обоих режимах.\n"
        "История отдельно для каждого режима и для каждого чата.",
        reply_markup=mode_reply_keyboard(),
    )


async def cmd_help(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    mode = load_user_mode(update.effective_chat.id)
    label = LABEL_OPENAI if mode == "openai" else LABEL_CLAUDE
    await update.message.reply_text(
        f"Сейчас активна:\n{label}\n\n"
        "Команды: /openai, /claude, /mode, /clear\n"
        "Текстом: mode openai, mode claude, /1, /2\n"
        "История: только ваш чат (папка data/telegram/<id>/).",
        reply_markup=mode_reply_keyboard(),
    )


async def cmd_openai(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    chat_id = update.effective_chat.id
    save_user_mode(chat_id, "openai")
    await update.message.reply_text(
        f"✅ Активна модель:\n{LABEL_OPENAI}",
        reply_markup=mode_reply_keyboard(),
    )


async def cmd_claude(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    chat_id = update.effective_chat.id
    save_user_mode(chat_id, "claude")
    await update.message.reply_text(
        f"✅ Активна модель:\n{LABEL_CLAUDE}",
        reply_markup=mode_reply_keyboard(),
    )


async def cmd_one(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await cmd_openai(update, context)


async def cmd_two(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await cmd_claude(update, context)


async def cmd_mode(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    chat_id = update.effective_chat.id
    if context.args:
        arg = context.args[0].lower()
        if arg in ("openai", "gpt", "1"):
            save_user_mode(chat_id, "openai")
            await update.message.reply_text(
                f"✅ Активна модель:\n{LABEL_OPENAI}\n\n(история с диска перезагружена)",
                reply_markup=mode_reply_keyboard(),
            )
            return
        if arg in ("claude", "anthropic", "2"):
            save_user_mode(chat_id, "claude")
            await update.message.reply_text(
                f"✅ Активна модель:\n{LABEL_CLAUDE}\n\n(история с диска перезагружена)",
                reply_markup=mode_reply_keyboard(),
            )
            return
        await update.message.reply_text(
            "Неизвестный аргумент. Пример: /mode openai или /mode claude",
            reply_markup=mode_reply_keyboard(),
        )
        return
    m = load_user_mode(chat_id)
    label = LABEL_OPENAI if m == "openai" else LABEL_CLAUDE
    await update.message.reply_text(
        f"Сейчас активна:\n{label}",
        reply_markup=mode_reply_keyboard(),
    )


async def cmd_clear(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    chat_id = update.effective_chat.id
    o_path, c_path, _ = paths_for_chat(chat_id)
    for p in (o_path, c_path):
        if p.is_file():
            p.unlink()
    await update.message.reply_text(
        "История этого чата в обоих режимах очищена.",
        reply_markup=mode_reply_keyboard(),
    )


async def on_text(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not update.message.text:
        return
    text = update.message.text.strip()
    if not text:
        return

    chat_id = update.effective_chat.id
    msg_id = update.message.message_id

    if text == KB_OPENAI:
        save_user_mode(chat_id, "openai")
        await update.message.reply_text(
            f"✅ Активна модель:\n{LABEL_OPENAI}",
            reply_markup=mode_reply_keyboard(),
        )
        return
    if text == KB_CLAUDE:
        save_user_mode(chat_id, "claude")
        await update.message.reply_text(
            f"✅ Активна модель:\n{LABEL_CLAUDE}",
            reply_markup=mode_reply_keyboard(),
        )
        return

    parsed = try_parse_mode_switch(text)
    if parsed == "help":
        await update.message.reply_text(
            "Переключение: кнопки внизу, /openai, /claude или mode claude / mode openai.",
            reply_markup=mode_reply_keyboard(),
        )
        return
    if parsed in ("openai", "claude"):
        save_user_mode(chat_id, parsed)
        lab = LABEL_OPENAI if parsed == "openai" else LABEL_CLAUDE
        await update.message.reply_text(
            f"✅ Активна модель:\n{lab}\n\n(история с диска перезагружена)",
            reply_markup=mode_reply_keyboard(),
        )
        return

    mode = load_user_mode(chat_id)
    o_path, c_path, _ = paths_for_chat(chat_id)

    openai_client = context.bot_data["openai_client"]
    anthropic_client = context.bot_data["anthropic_client"]

    await update.message.chat.send_action(ChatAction.TYPING)

    if mode == "openai":
        messages = prepare_openai_session(o_path)
        messages.append({"role": "user", "content": text})
        try:
            reply = await asyncio.to_thread(
                chat_completion_openai, openai_client, messages
            )
        except Exception as e:
            messages.pop()
            logger.exception("OpenAI error")
            await update.message.reply_text(
                f"Ошибка API: {e}",
                reply_markup=mode_reply_keyboard(),
            )
            return
        messages.append({"role": "assistant", "content": reply})
        save_openai_history(messages, o_path)
        await send_long_reply(
            update,
            format_bot_answer("openai", reply),
            reply_to=msg_id,
        )
        return

    claude_system, claude_messages = prepare_claude_session(c_path)
    claude_messages.append({"role": "user", "content": text})
    try:
        turn = await asyncio.to_thread(
            claude_messages_with_thinking,
            anthropic_client,
            system=claude_system,
            messages=claude_messages,
        )
    except Exception as e:
        claude_messages.pop()
        logger.exception("Claude error")
        await update.message.reply_text(
            f"Ошибка API: {e}",
            reply_markup=mode_reply_keyboard(),
        )
        return

    claude_messages.append({"role": "assistant", "content": turn.assistant_content})
    save_claude_history(claude_system, claude_messages, c_path)

    await send_long_reply(
        update,
        format_bot_answer("claude", turn.reply_text),
        reply_to=msg_id,
    )


def main() -> None:
    token = get_bot_token()
    app = Application.builder().token(token).build()
    app.bot_data["openai_client"] = make_openai_client()
    app.bot_data["anthropic_client"] = make_anthropic_client()

    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("help", cmd_help))
    app.add_handler(CommandHandler("openai", cmd_openai))
    app.add_handler(CommandHandler("claude", cmd_claude))
    app.add_handler(CommandHandler("mode", cmd_mode))
    app.add_handler(CommandHandler("clear", cmd_clear))
    app.add_handler(CommandHandler("1", cmd_one))
    app.add_handler(CommandHandler("2", cmd_two))
    app.add_handler(
        MessageHandler(filters.TEXT & ~filters.COMMAND, on_text)
    )

    logger.info("Бот запущен")
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
