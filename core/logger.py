import logging


def setup_logging(level: int | str = logging.INFO) -> None:
    """Настройка вывода сообщения приложения"""
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
