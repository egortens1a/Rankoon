import logging


def configure_logging(level: str = "INFO") -> None:
    """Configure application-wide console logging."""
    logging.basicConfig(
        level=logging.WARNING,
        format=(
            "%(asctime)s [%(levelname)s] "
            "%(name)s - %(message)s"
        ),
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    logging.getLogger("rankoon").setLevel(level.upper())
    logging.getLogger("__main__").setLevel(level.upper())