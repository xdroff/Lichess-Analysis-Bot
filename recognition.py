"""Распознавание шахматной позиции на изображении.

Используется модель ChessQ Lite V5 (INT8 ONNX, 36 МБ) — та же, что lichess
применяет в редакторе доски ("From image"). Модель запускается локально
через onnxruntime на CPU, без внешних API и лимитов.

Ссылки:
  * веса:     https://huggingface.co/joelseytre/chessq-lite
  * референс: https://github.com/JSeytre/chessqueries/blob/main/chessqueries/PORTABLE.md

Контракт модели:
  вход      image    float32 [1, 3, 644, 644]  (RGB, CHW, ImageNet-нормализация)
  выход     logits   float32 [1, 64, 13]       (клетки в порядке FEN: a8…h1)
  выход     direction float32 [1, 2]           (cos, sin направления e1→e8)
  классы    ".PNBRQKpnbrqk" — пустая клетка, белые PNBRQK, чёрные pnbrqk

FEN из логитов — канонический (модель сама учитывает ракурс съёмки);
direction говорит лишь, чья сторона была внизу на фото (для отображения).
Сторона хода моделью не предсказывается — ставим белых по умолчанию,
права рокировки выводим из позиции через python-chess.
"""

import hashlib
import io
import logging
import re
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import chess
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

import config

logger = logging.getLogger(__name__)

PIECES = ".PNBRQKpnbrqk"
# cos(100°): если cos направления e1→e8 меньше этого значения,
# значит угол выходит за ±100° и внизу на фото — чёрные.
_WHITE_VIEW_COSINE = float(np.cos(np.radians(100)))

_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
_EMPTY_RUN = re.compile(r"\.+")


class RecognitionError(Exception):
    """Позицию не удалось распознать — пользователь должен прислать другое фото."""


@dataclass(frozen=True)
class RecognitionResult:
    fen: str          # канонический FEN (ход белых по умолчанию, рокировка выведена из позиции)
    orientation: str  # "white" / "black" — чья сторона была внизу на фото


# --- Загрузка модели -------------------------------------------------------


def _sha256_matches(path: Path, expected: str) -> bool:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest() == expected


def ensure_model() -> Path:
    """Возвращает путь к файлу модели; при первом запуске скачивает её с Hugging Face."""
    path = config.MODEL_DIR / config.MODEL_FILENAME
    if path.exists() and _sha256_matches(path, config.MODEL_SHA256):
        return path
    if path.exists():
        logger.warning("Файл модели повреждён, скачиваю заново: %s", path)
        path.unlink()

    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    logger.info("Скачиваю модель ChessQ (~36 МБ) с %s", config.MODEL_URL)

    last_error: Exception | None = None
    for attempt in (1, 2):
        try:
            started = time.monotonic()
            with urllib.request.urlopen(config.MODEL_URL, timeout=120) as response, open(partial, "wb") as out:
                while chunk := response.read(1024 * 512):
                    out.write(chunk)
            if not _sha256_matches(partial, config.MODEL_SHA256):
                raise IOError("SHA-256 скачанного файла не совпал с манифестом")
            partial.replace(path)
            logger.info("Модель скачана и проверена за %.1f с: %s", time.monotonic() - started, path)
            return path
        except Exception as error:  # noqa: BLE001 — обрабатываем любые сбои сети/диска
            last_error = error
            logger.warning("Попытка %d/%d скачать модель не удалась: %s", attempt, 2, error)
            partial.unlink(missing_ok=True)
    raise RuntimeError(f"Не удалось скачать модель распознавания: {last_error}")


# --- Инференс ---------------------------------------------------------------


class Recognizer:
    """Потокобезопасная обёртка над ONNX-сессией (run можно звать из to_thread)."""

    def __init__(self, model_path: Path):
        options = ort.SessionOptions()
        # параметры из валидационного протокола модели
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(model_path), options, providers=["CPUExecutionProvider"]
        )
        output_names = [output.name for output in self._session.get_outputs()]
        if "logits" not in output_names:
            raise RuntimeError(f"Неожиданные выходы модели: {output_names}")
        self._output_names = ["logits"] + (["direction"] if "direction" in output_names else [])
        self._input_size = self._session.get_inputs()[0].shape[3] or config.MODEL_INPUT_SIZE

    def recognize(self, image_bytes: bytes) -> RecognitionResult:
        tensor = self._preprocess(image_bytes)
        outputs = dict(zip(self._output_names, self._session.run(self._output_names, {"image": tensor})))

        placement = self._placement(outputs["logits"][0])
        orientation = (
            self._orientation(outputs["direction"][0]) if "direction" in outputs else "white"
        )
        fen = self._finalize_fen(placement)
        self._sanity_check(fen)
        return RecognitionResult(fen=fen, orientation=orientation)

    # -- подготовка тензора --------------------------------------------------

    def _preprocess(self, image_bytes: bytes) -> np.ndarray:
        """Референсный препроцессинг: RGB → /255 → resize 644×644 (bilinear,
        c anti-alias) → ImageNet-нормализация → CHW float32."""
        image = ImageOps.exif_transpose(Image.open(io.BytesIO(image_bytes)))
        image = image.convert("RGB")
        size = (self._input_size, self._input_size)
        if image.size != size:
            # reducing_gap приближает билинейный ресайз к anti-alias-варианту
            # из torchvision, на котором модель валидировалась
            image = image.resize(size, Image.Resampling.BILINEAR, reducing_gap=2.0)
        array = np.asarray(image, dtype=np.float32) / np.float32(255.0)
        array = (array.transpose(2, 0, 1) - _MEAN) / _STD  # HWC → CHW + нормализация
        return array[np.newaxis]

    # -- декодирование выходов ------------------------------------------------

    @staticmethod
    def _placement(logits: np.ndarray) -> str:
        """logits формы (64, 13) → поле FEN (8 рядов a8…h1)."""
        if logits.shape != (64, len(PIECES)) or not np.isfinite(logits).all():
            raise RuntimeError(f"Некорректный выход модели: shape={logits.shape}")
        labels = logits.argmax(-1)
        ranks = []
        for rank in range(8):
            row = "".join(PIECES[label] for label in labels[rank * 8 : (rank + 1) * 8])
            ranks.append(_EMPTY_RUN.sub(lambda match: str(len(match.group())), row))
        return "/".join(ranks)

    @staticmethod
    def _orientation(direction: np.ndarray) -> str:
        """direction (cos, sin) → кто был внизу на фото.

        Вектор направлен от e1 к e8: cos — «вверх» по кадру, sin — «вправо».
        Углы в пределах ±100° — белые внизу, остальные — чёрные.
        """
        cos = float(direction[0])
        return "black" if cos < _WHITE_VIEW_COSINE else "white"

    # -- сборка валидного FEN --------------------------------------------------

    @staticmethod
    def _finalize_fen(placement: str) -> str:
        try:
            # стартуем с полных прав и чистим их по фактической расстановке:
            # право остаётся, только если король и ладья на домашних клетках
            board = chess.Board(f"{placement} w KQkq - 0 1")
        except ValueError as error:
            raise RecognitionError("распознанное поле не удалось разобрать") from error
        board.castling_rights = board.clean_castling_rights()
        return board.fen()

    @staticmethod
    def _sanity_check(fen: str) -> None:
        board = chess.Board(fen)
        total = chess.popcount(board.occupied)
        white_kings = chess.popcount(board.pieces_mask(chess.KING, chess.WHITE))
        black_kings = chess.popcount(board.pieces_mask(chess.KING, chess.BLACK))
        if total == 0:
            raise RecognitionError(
                "на изображении не видно шахматной доски. "
                "Пришлите фото, где доска попадает в кадр целиком."
            )
        if white_kings != 1 or black_kings != 1:
            raise RecognitionError(
                "не удалось найти обоих королей — позиция распознана неточно. "
                "Попробуйте фото с более крупным планом доски."
            )
        if total > 32:
            raise RecognitionError(
                "распознано больше 32 фигур — позиция выглядит некорректно."
            )
        if board.pawns & (chess.BB_RANK_1 | chess.BB_RANK_8):
            raise RecognitionError(
                "пешки на крайних горизонталях — позиция выглядит некорректно."
            )
