"""Logs structures et uniformes pour toutes les etapes du pipeline.

Plutot que chaque script appelle logging.getLogger(...) a sa facon, on passe tous par
get_logger() ici : meme format de message, et un fichier .log dedie par etape dans logs/.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any


def get_logger(name: str, params: dict[str, Any] | None = None) -> logging.Logger:
    """Cree (ou reutilise) un logger nomme `name`, qui ecrit a la fois dans la console
    et dans un fichier logs/<nom_etape>.log."""
    logger = logging.getLogger(name)
    if logger.handlers:
        # Le logger a deja ete configure avant (ex. appele deux fois dans le meme
        # processus) -- on ne veut pas dupliquer les handlers, sinon chaque message
        # s'afficherait plusieurs fois.
        return logger

    level_str = "INFO"
    fmt = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    logs_dir = Path("logs")
    if params is not None:
        # Permet de surcharger le niveau de log et le format depuis configs/params.yaml.
        level_str = params.get("logging", {}).get("level", level_str)
        fmt = params.get("logging", {}).get("format", fmt)
        logs_dir = Path(params["paths"].get("logs_dir", "logs"))

    logs_dir.mkdir(parents=True, exist_ok=True)
    level = getattr(logging, level_str, logging.INFO)
    logger.setLevel(level)

    formatter = logging.Formatter(fmt)

    # Handler 1 : affiche les messages dans le terminal.
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # Handler 2 : ecrit les memes messages dans un fichier dedie, pour garder une trace
    # meme apres la fermeture du terminal (tracabilite demandee par la Tache 3).
    step_name = name.split(".")[-1]
    file_handler = logging.FileHandler(logs_dir / f"{step_name}.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    # Evite que les messages remontent aussi au logger racine (qui les afficherait
    # une deuxieme fois).
    logger.propagate = False
    return logger
