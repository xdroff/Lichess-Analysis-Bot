"""Ссылки на lichess.org для распознанной позиции."""


def editor_url(fen: str, orientation: str = "white") -> str:
    """Ссылка на редактор доски lichess с заданной позицией.

    Пробелы в FEN заменяются на подчёркивания — формат, который понимает
    https://lichess.org/editor/<FEN>. Ключ API не нужен.

    orientation — кто внизу доски при открытии ("white"/"black"): доска
    откроется так же, как выглядела на фото. В редакторе позицию можно
    сразу поправить и продолжить — например, перейти в анализ.
    """
    return f"https://lichess.org/editor/{fen.replace(' ', '_')}?color={orientation}"
