"""Logging structure pour toutes les etapes du pipeline.

Chaque module appelle get_logger(__name__, params) : les logs partent sur la
console ET dans logs/<nom_etape>.log, avec un format uniforme.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any


def get_logger(name: str, params: dict[str, Any] | None = None) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger  # deja configure (evite les doublons de handlers)

    level_str = "INFO"
    fmt = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    logs_dir = Path("logs")
    if params is not None:
        level_str = params.get("logging", {}).get("level", level_str)
        fmt = params.get("logging", {}).get("format", fmt)
        logs_dir = Path(params["paths"].get("logs_dir", "logs"))

    logs_dir.mkdir(parents=True, exist_ok=True)
    level = getattr(logging, level_str, logging.INFO)
    logger.setLevel(level)

    formatter = logging.Formatter(fmt)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    step_name = name.split(".")[-1]
    file_handler = logging.FileHandler(logs_dir / f"{step_name}.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    logger.propagate = False
    return logger
