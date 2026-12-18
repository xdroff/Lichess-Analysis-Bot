FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Сначала только зависимости — слой с pip-кэшем переживает смены кода
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY bot.py recognition.py lichess.py config.py ./

# Отдельный пользователь вместо root; models/ будет смонтирован volume'ом
RUN useradd --create-home bot \
    && mkdir -p /app/models \
    && chown -R bot:bot /app
USER bot

# Модель ChessQ (~36 МБ) скачается с Hugging Face при первом запуске в volume ./models
CMD ["python", "bot.py"]
