"""Быстрая проверка распознавания без Telegram.

1) Рендерит известные позиции через lichess (экспорт картинки доски, вид белых)
   и сверяет результат распознавания.
2) Поворачивает те же картинки на 180° — прокси фото «со стороны чёрных» —
   и проверяет, что FEN остался каноническим, а ориентация стала black.

Запуск:  python test_recognition.py
"""

import io
import sys
import urllib.parse
import urllib.request
from PIL import Image

import chess

from recognition import RecognitionError, Recognizer, ensure_model

TEST_FENS = [
    "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
    "r2q1rk1/2p2ppp/2np1N2/1pb1p1B1/p3P3/1B1P1Q1P/PPP2PP1/R4RK1 w - - 0 1",
    "6k1/4K1pp/1p2p3/2r5/5P2/p6P/6P1/8 b - - 0 42",
]
RENDER_URL = "https://lichess1.org/export/fen.gif"


def render(fen: str) -> bytes:
    url = f"{RENDER_URL}?fen={urllib.parse.quote(fen)}&color=white&theme=brown&piece=cburnett"
    with urllib.request.urlopen(url, timeout=30) as response:
        return response.read()


def png_bytes(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def main() -> int:
    recognizer = Recognizer(ensure_model())
    failures = 0

    for fen in TEST_FENS:
        expected = chess.Board(fen)
        board_image = Image.open(io.BytesIO(render(fen))).convert("RGB")

        for label, image_bytes in (
            ("вид белых", png_bytes(board_image)),
            ("поворот 180°", png_bytes(board_image.rotate(180))),
        ):
            expected_orientation = "white" if label == "вид белых" else "black"
            try:
                result = recognizer.recognize(image_bytes)
            except RecognitionError as error:
                print(f"FAIL [{label}] {fen}: {error}")
                failures += 1
                continue
            got = chess.Board(result.fen)
            fen_ok = got.board_fen() == expected.board_fen()
            castling_ok = got.clean_castling_rights() == expected.clean_castling_rights()
            orientation_ok = result.orientation == expected_orientation
            ok = fen_ok and castling_ok and orientation_ok
            if not ok:
                failures += 1
            print(
                f"{'OK  ' if ok else 'FAIL'} [{label}] поле={'✓' if fen_ok else '✗'} "
                f"рокировка={'✓' if castling_ok else '✗'} ориентация={'✓' if orientation_ok else '✗'} "
                f"→ {result.fen} ({result.orientation})"
            )

    print("Итог: все проверки пройдены" if failures == 0 else f"Итог: провалено проверок: {failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
