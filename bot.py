"""Telegram-бот: фото шахматной позиции → ссылка на редактор доски lichess.org.

Пользователь присылает изображение (фото, файл-картинку или альбом) —
бот локально распознаёт позицию моделью ChessQ и отвечает ссылкой вида
https://lichess.org/editor/<FEN>?color=<white|black>
"""

import asyncio
import logging
import sys
from io import BytesIO
from pathlib import Path

from aiogram import Bot, Dispatcher, F, Router
from aiogram.enums import ChatAction
from aiogram.exceptions import TelegramConflictError, TelegramUnauthorizedError
from aiogram.filters import Command, CommandStart
from aiogram.types import Message

import config
from lichess import editor_url
from recognition import Recognizer, RecognitionError, ensure_model

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("lichess_analysis_bot")

router = Router(name="main")

# Заполняется в main() перед стартом поллинга
recognizer: Recognizer

TEXT_START = (
    "Привет! Пришли мне фото или скриншот шахматной позиции — я распознаю её "
    "и пришлю ссылку на неё в редакторе доски lichess.org.\n\n"
    "Доска должна попадать в кадр целиком, лучше с видом сверху.\n"
    "На чей ход модель не смотрит: позиция откроется с ходом белых."
)
TEXT_NOT_AN_IMAGE = "Это не похоже на изображение. Пришлите фото или скриншот позиции."
TEXT_FAILED = "Не удалось распознать позицию 🤔\n\n{reason}"
TEXT_ERROR = "Произошла внутренняя ошибка, попробуйте ещё раз чуть позже."

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".heic", ".heif"}


@router.message(CommandStart())
async def cmd_start(message: Message) -> None:
    await message.answer(TEXT_START)


@router.message(Command("help"))
async def cmd_help(message: Message) -> None:
    await message.answer(TEXT_START)


@router.message(F.photo)
async def on_photo(message: Message, bot: Bot) -> None:
    # Telegram присылает несколько размеров одной фотографии — берём самый крупный
    await handle_image(message, bot, message.photo[-1].file_id)


@router.message(F.document)
async def on_document(message: Message, bot: Bot) -> None:
    document = message.document
    is_image = bool(document.mime_type and document.mime_type.startswith("image/"))
    if not is_image and document.file_name:
        is_image = Path(document.file_name).suffix.lower() in IMAGE_EXTENSIONS
    if not is_image:
        await message.answer(TEXT_NOT_AN_IMAGE)
        return
    await handle_image(message, bot, document.file_id)


@router.message()
async def fallback(message: Message) -> None:
    await message.answer(TEXT_NOT_AN_IMAGE)


async def handle_image(message: Message, bot: Bot, file_id: str) -> None:
    try:
        await bot.send_chat_action(chat_id=message.chat.id, action=ChatAction.TYPING)
        buffer = BytesIO()
        await bot.download(file_id, destination=buffer)
        # инференс на CPU блокирующий — уводим из event loop
        result = await asyncio.to_thread(recognizer.recognize, buffer.getvalue())
    except RecognitionError as error:
        await message.answer(TEXT_FAILED.format(reason=error))
        return
    except Exception:  # noqa: BLE001
        logger.exception("Ошибка при обработке изображения (chat_id=%s)", message.chat.id)
        await message.answer(TEXT_ERROR)
        return

    logger.info(
        "chat_id=%s: распознано %s (orientation=%s)", message.chat.id, result.fen, result.orientation
    )
    await message.answer(editor_url(result.fen, result.orientation))


async def main() -> None:
    global recognizer
    if not config.BOT_TOKEN:
        sys.exit("BOT_TOKEN не задан: создайте .env по образцу .env.example или передайте переменную окружения")

    # Модель скачивается/проверяется один раз при старте (кэш в models/)
    recognizer = Recognizer(ensure_model())

    bot = Bot(config.BOT_TOKEN)
    dp = Dispatcher()
    dp.include_router(router)
    await bot.delete_webhook(drop_pending_updates=True)
    logger.info("Бот запущен, жду изображения позиций…")
    try:
        await dp.start_polling(bot)
    except TelegramUnauthorizedError:
        sys.exit("Неверный BOT_TOKEN — проверьте токен, выданный @BotFather")
    except TelegramConflictError:
        sys.exit("Этот токен уже используется другим процессом (409 conflict)")
    finally:
        await bot.session.close()


if __name__ == "__main__":
    asyncio.run(main())
