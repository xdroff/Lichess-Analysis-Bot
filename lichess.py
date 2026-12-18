"""Ссылки на lichess.org для распознанной позиции."""


def analysis_url(fen: str, orientation: str = "white") -> str:
    """Ссылка на доску анализа lichess с заданной позицией.

    Пробелы в FEN заменяются на подчёркивания — формат, который понимает
    https://lichess.org/analysis/<FEN>. Ключ API не нужен.

    orientation — кто внизу доски при открытии ("white"/"black"): ссылка
    откроется так же, как выглядела доска на фото.
    """
    return f"https://lichess.org/analysis/{fen.replace(' ', '_')}?color={orientation}"
