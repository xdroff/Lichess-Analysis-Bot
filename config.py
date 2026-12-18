"""Конфигурация бота — всё берётся из переменных окружения.

В docker значения приходят через env_file (.env), локально python-dotenv
подхватит файл .env из корня проекта, если он есть.
"""

import os
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # python-dotenv не установлен — берём переменные из окружения как есть
    pass

BOT_TOKEN = os.environ.get("BOT_TOKEN", "")

# --- Модель распознавания ChessQ Lite V5 (INT8 ONNX) -----------------------
# Та же модель, что lichess использует в редакторе доски ("From image").
# Артефакт: https://huggingface.co/joelseytre/chessq-lite
MODEL_DIR = Path(os.environ.get("MODEL_DIR", Path(__file__).parent / "models"))
MODEL_FILENAME = "cq-vit-s-644-v5-seed1-onnx-int8-r1.onnx"
MODEL_URL = "https://huggingface.co/joelseytre/chessq-lite/resolve/main/" + MODEL_FILENAME
# SHA-256 из манифеста SHA256SUMS-v5 репозитория модели
MODEL_SHA256 = "334c8b19b4f3fd92e95f74ec75e0e34e86e5c95bcd7c090c972d126497bd5da3"
# Размер входа модели в пикселях (644 × 644)
MODEL_INPUT_SIZE = 644
