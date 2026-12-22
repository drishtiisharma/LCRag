"""
Configure application-wide logging
"""
import sys
from loguru import logger

def configure_logging(level: str = "INFO") -> None:
    logger.remove()

    logger.add(
        sys.stderr,
        level = level,
        format = (
            "{time:YYYY-MM-DD HH:mm:ss} |"
            "{level} | {name}:{function}:{line} | {message}"
        ),
    )