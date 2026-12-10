"""Logging setup."""

import logging


def configure_logging(level: int) -> None:
    logging.basicConfig(level=level)
