# Текстовый ассистент (ProxyAPI + Telegram)

Два режима работы с ИИ через [ProxyAPI](https://proxyapi.ru/): **OpenAI-совместимый Chat Completions** и **Claude Sonnet** с extended thinking (размышления используются на стороне API, в Telegram в чат выводится только готовый ответ). Есть **консольная** версия и **Telegram-бот** с отдельной историей на пользователя.

## Требования

- Python 3.10+
- Ключ ProxyAPI (личный кабинет: [console.proxyapi.ru](https://console.proxyapi.ru/))
- Для бота: токен у [@BotFather](https://t.me/BotFather)

## Установка

```bash
git clone <url-репозитория>
cd text_agent
python -m venv venv
```

**Windows (PowerShell):**

```powershell
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**Linux / macOS:**

```bash
source venv/bin/activate
pip install -r requirements.txt
```

## Переменные окружения

Создайте файл `.env` в корне проекта (его не коммитят; пример имён переменных ниже).

| Переменная | Обязательно | Описание |
|------------|-------------|----------|
| `api_key` или `OPENAI_API_KEY` | да | Ключ ProxyAPI (Bearer для OpenAI и Anthropic) |
| `telegram_token` или `TELEGRAM_BOT_TOKEN` | только для бота | Токен Telegram-бота |
| `CHAT_MODEL` | нет | Модель OpenAI (по умолчанию `gpt-4o-mini`) |
| `CLAUDE_MODEL` | нет | Модель Claude (по умолчанию `claude-sonnet-4-5`) |
| `THINKING_BUDGET_TOKENS` | нет | Бюджет thinking для Claude (по умолчанию `10000`) |
| `CLAUDE_MAX_TOKENS` | нет | Верхний предел ответа Claude (должен быть больше бюджета thinking) |

Пример (значения подставьте свои):

```env
api_key=sk-...
telegram_token=123456:ABC...
```

## Консоль (`agent.py`)

```bash
python agent.py
```

- История: `chat_history.json` (OpenAI), `chat_history_claude.json` (Claude).
- Выход: `exit`, `quit`, `выход`, `q` и т.п.
- Смена режима: `mode openai` / `mode claude`, `/mode openai`, `/1` / `/2` и т.д. (см. `try_parse_mode_switch` в `agent.py`).

## Telegram-бот (`telegram_bot.py`)

```bash
python telegram_bot.py
```

Оставьте процесс запущенным. **Одновременно должен работать только один экземпляр** бота с одним токеном — иначе Telegram вернёт `409 Conflict` (другой процесс уже делает `getUpdates`).

- Команды: `/start`, `/help`, `/openai`, `/claude`, `/mode`, `/mode openai`, `/mode claude`, `/clear`, `/1`, `/2`.
- Кнопки внизу экрана: переключение режима.
- История по чатам: каталог `data/telegram/<chat_id>/` (в git не попадает).

## Зависимости

См. `requirements.txt`: `openai`, `anthropic`, `python-dotenv`, `python-telegram-bot`.

## Примечание

Доступ к интернету у моделей в этом проекте **не подключён** — используется обычный чат API без web search; ответы идут из контекста диалога и обучения моделей.
