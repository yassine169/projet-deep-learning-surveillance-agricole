from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

NDVI_MONTHS = [4, 5, 6, 7, 8, 9, 10]
NDVI_COLUMNS = [f"ndvi_{m:02d}" for m in NDVI_MONTHS]
WEATHER_COLUMNS = ["avg_temp_nasa", "rainfall_mm_nasa"]

UNKNOWN_COUNTY_TOKEN = "__unknown__"


def build_county_vocab(train_df: pd.DataFrame) -> dict[str, int]:
    """Vocabulaire comte->indice construit UNIQUEMENT sur le train (jamais sur val/test,
    qui contiennent par construction des comtes jamais vus -- decoupage par entite, Tache 3).
    L'indice 0 est reserve au token "comte inconnu" pour tout comte absent du train."""
    counties = sorted(train_df["fips"].unique())
    vocab = {UNKNOWN_COUNTY_TOKEN: 0}
    for i, fips in enumerate(counties, start=1):
        vocab[fips] = i
    return vocab


def save_county_vocab(vocab: dict[str, int], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(vocab, ensure_ascii=False, indent=2), encoding="utf-8")


def load_county_vocab(path: str | Path) -> dict[str, int]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _normalize(df: pd.DataFrame, columns: list[str], norm_stats: dict) -> pd.DataFrame:
    """Normalisation train-only (Tache 3). Un epsilon protege d'une division par zero quand
    une colonne n'a aucune variance sur le train (ex. mode `sample: true` avec une seule
    annee : la meteo, identique pour tout le monde cette annee-la, a un ecart-type de 0) --
    sans ca, le resultat degenere en NaN qui se propage dans tout le modele (bug reel trouve
    en CI, voir docs/rapport/rapport_tache4.md)."""
    df = df.copy()
    for col in columns:
        stats = norm_stats[col]
        df[col] = (df[col] - stats["mean"]) / (stats["std"] + 1e-8)
    return df


class MultimodalDataset(Dataset):
    """Lit les CSV deja produits par le pipeline DataOps (data/processed), aucun
    pretraitement duplique : normalisation appliquee avec les stats deja calculees
    train-only en Tache 3 (data/processed/normalization_stats.json)."""

    def __init__(
        self,
        csv_path: str | Path,
        norm_stats_path: str | Path,
        county_vocab: dict[str, int],
        modalities: list[str],
        county_unk_dropout_p: float = 0.0,
    ) -> None:
        """county_unk_dropout_p : probabilite de remplacer, a l'entrainement, l'indice du
        VRAI comte par l'indice "inconnu" (0). Sans ca, l'embedding "inconnu" -- utilise
        pour TOUS les comtes de validation/test, jamais vus au train (decoupage par
        entite) -- n'est jamais mis a jour par la descente de gradient, puisqu'aucune
        ligne de train ne l'utilise. A activer uniquement sur le dataset d'entrainement
        (voir docs/rapport/rapport_tache4.md pour l'analyse du probleme et du correctif)."""
        self.modalities = modalities
        self.county_unk_dropout_p = county_unk_dropout_p
        df = pd.read_csv(csv_path, dtype={"fips": str})
        norm_stats = json.loads(Path(norm_stats_path).read_text(encoding="utf-8"))

        if "weather" in modalities:
            df = _normalize(df, WEATHER_COLUMNS, norm_stats)
        if "ndvi" in modalities:
            df = _normalize(df, [c for c in NDVI_COLUMNS if c in df.columns], norm_stats)

        self.df = df
        self.county_vocab = county_vocab

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]
        sample: dict[str, torch.Tensor] = {}
        mask: dict[str, torch.Tensor] = {}

        if "county" in self.modalities:
            county_idx = self.county_vocab.get(row["fips"], self.county_vocab[UNKNOWN_COUNTY_TOKEN])
            if self.county_unk_dropout_p > 0 and np.random.random() < self.county_unk_dropout_p:
                county_idx = self.county_vocab[UNKNOWN_COUNTY_TOKEN]
            sample["county"] = torch.tensor(county_idx, dtype=torch.long)
            mask["county"] = torch.tensor(1.0)

        if "weather" in self.modalities:
            values = row[WEATHER_COLUMNS].to_numpy(dtype="float32")
            sample["weather"] = torch.tensor(values, dtype=torch.float32)
            mask["weather"] = torch.tensor(1.0)

        if "ndvi" in self.modalities:
            values = row[NDVI_COLUMNS].to_numpy(dtype="float32")
            present = not np.isnan(values).all()
            values = np.nan_to_num(values, nan=0.0)
            sample["ndvi"] = torch.tensor(values, dtype=torch.float32)
            mask["ndvi"] = torch.tensor(1.0 if present else 0.0)

        y = torch.tensor(row["yield_bu_ac"], dtype=torch.float32)
        return {"inputs": sample, "mask": mask, "y": y}


def collate_fn(batch: list[dict]) -> dict:
    """Empile les echantillons par modalite. Les tailles sont deja fixes ici (pas de
    sequence/texte a padder), mais la fonction reste le point unique ou un vrai padding
    serait ajoute si une modalite a longueur variable etait introduite plus tard."""
    modalities = batch[0]["inputs"].keys()
    inputs = {m: torch.stack([b["inputs"][m] for b in batch]) for m in modalities}
    mask = {m: torch.stack([b["mask"][m] for b in batch]) for m in modalities}
    y = torch.stack([b["y"] for b in batch])
    return {"inputs": inputs, "mask": mask, "y": y}
