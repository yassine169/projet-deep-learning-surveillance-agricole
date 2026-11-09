"""Prototype PyTorch du module de fusion decrit dans docs/partie_B_fusion.md (B.3).

Encodeurs legers par modalite (embeddings categoriels crop/country, MLP pour
meteo/NDVI) + modulation FiLM (crop/country modulent meteo et NDVI, justifie
par l'interaction conditionnelle mesuree en B.2) + porte GMU + tete de
prediction du rendement.

Ce prototype execute une VRAIE passe avant sur un vrai batch issu de
data/processed/train.csv (voir le bloc __main__ et tests/test_fusion_module.py).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.common.config import load_params


class FiLMGenerator(nn.Module):
    """Predit (gamma, beta) a partir du vecteur de conditionnement categoriel."""

    def __init__(self, cond_dim: int, out_dim: int) -> None:
        super().__init__()
        self.net = nn.Linear(cond_dim, 2 * out_dim)
        self.out_dim = out_dim

    def forward(self, cond: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        gamma_beta = self.net(cond)
        gamma, beta = gamma_beta[:, : self.out_dim], gamma_beta[:, self.out_dim :]
        return gamma, beta


class FusionModule(nn.Module):
    """Module de fusion complet : embeddings + encodeurs + FiLM + porte GMU + tete.

    Args:
        n_crops, n_countries: cardinalite des variables categorielles.
        n_weather_features: nombre de variables meteo continues.
        n_ndvi_features: nombre de variables NDVI continues (1 ici).
    """

    def __init__(
        self,
        n_crops: int,
        n_countries: int,
        n_weather_features: int,
        n_ndvi_features: int = 1,
        crop_emb_dim: int = 8,
        country_emb_dim: int = 4,
        weather_hidden_dim: int = 16,
        ndvi_hidden_dim: int = 8,
    ) -> None:
        super().__init__()
        self.crop_embedding = nn.Embedding(n_crops, crop_emb_dim)
        self.country_embedding = nn.Embedding(n_countries, country_emb_dim)

        self.weather_encoder = nn.Sequential(
            nn.Linear(n_weather_features, weather_hidden_dim),
            nn.ReLU(),
            nn.Linear(weather_hidden_dim, weather_hidden_dim),
            nn.ReLU(),
        )
        self.ndvi_encoder = nn.Sequential(
            nn.Linear(n_ndvi_features, ndvi_hidden_dim),
            nn.ReLU(),
        )

        cond_dim = crop_emb_dim + country_emb_dim
        self.film_weather = FiLMGenerator(cond_dim, weather_hidden_dim)
        self.film_ndvi = FiLMGenerator(cond_dim, ndvi_hidden_dim)

        continuous_dim = weather_hidden_dim + ndvi_hidden_dim
        self.gate = nn.Linear(continuous_dim, continuous_dim)

        fused_dim = cond_dim + continuous_dim
        self.head = nn.Sequential(
            nn.Linear(fused_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
        )

    def forward(
        self,
        crop_idx: torch.Tensor,
        country_idx: torch.Tensor,
        x_weather: torch.Tensor,
        x_ndvi: torch.Tensor,
        mask_weather: torch.Tensor | None = None,
        mask_ndvi: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch_size = crop_idx.shape[0]
        if mask_weather is None:
            mask_weather = torch.ones(batch_size, 1, device=crop_idx.device)
        if mask_ndvi is None:
            mask_ndvi = torch.ones(batch_size, 1, device=crop_idx.device)

        e_crop = self.crop_embedding(crop_idx)
        e_country = self.country_embedding(country_idx)
        cond = torch.cat([e_crop, e_country], dim=-1)

        h_weather = self.weather_encoder(x_weather) * mask_weather
        h_ndvi = self.ndvi_encoder(x_ndvi) * mask_ndvi

        gamma_w, beta_w = self.film_weather(cond)
        h_weather = gamma_w * h_weather + beta_w

        gamma_n, beta_n = self.film_ndvi(cond)
        h_ndvi = gamma_n * h_ndvi + beta_n

        u = torch.cat([h_weather, h_ndvi], dim=-1)
        g = torch.sigmoid(self.gate(u))
        z_continu = g * u

        z = torch.cat([cond, z_continu], dim=-1)
        y_hat = self.head(z)
        return y_hat.squeeze(-1)


WEATHER_COLUMNS = ["rainfall_mm_kaggle", "pesticides_tonnes", "avg_temp_kaggle", "avg_temp_nasa", "rainfall_mm_nasa"]
NDVI_COLUMNS = ["ndvi_mean"]


def build_batch_from_dataframe(
    df: pd.DataFrame, crop_to_idx: dict, country_to_idx: dict
) -> dict[str, torch.Tensor]:
    """Convertit un DataFrame (meme format que data/processed/train.csv) en tenseurs."""
    return {
        "crop_idx": torch.tensor(df["crop"].map(crop_to_idx).values, dtype=torch.long),
        "country_idx": torch.tensor(df["country"].map(country_to_idx).values, dtype=torch.long),
        "x_weather": torch.tensor(df[WEATHER_COLUMNS].values, dtype=torch.float32),
        "x_ndvi": torch.tensor(df[NDVI_COLUMNS].values, dtype=torch.float32),
        "y": torch.tensor(df["yield_hg_ha"].values, dtype=torch.float32),
    }


def demo_forward_pass_on_real_batch() -> None:
    """Execute une vraie passe avant sur un vrai batch de data/processed/train.csv."""
    params = load_params()
    df_train = pd.read_csv(params["paths"]["train_csv"])

    crops = sorted(df_train["crop"].unique())
    countries = sorted(df_train["country"].unique())
    crop_to_idx = {c: i for i, c in enumerate(crops)}
    country_to_idx = {c: i for i, c in enumerate(countries)}

    batch_df = df_train.sample(n=32, random_state=params["seed"])
    batch = build_batch_from_dataframe(batch_df, crop_to_idx, country_to_idx)

    model = FusionModule(
        n_crops=len(crops), n_countries=len(countries), n_weather_features=len(WEATHER_COLUMNS)
    )
    model.eval()
    with torch.no_grad():
        y_hat = model(batch["crop_idx"], batch["country_idx"], batch["x_weather"], batch["x_ndvi"])

    print(f"Batch reel : {len(batch_df)} lignes issues de {params['paths']['train_csv']}")
    print(f"y_hat.shape = {tuple(y_hat.shape)} (attendu : ({len(batch_df)},))")
    print(f"y_hat[:5] = {y_hat[:5].tolist()}")
    print(f"NaN presents : {torch.isnan(y_hat).any().item()}")


if __name__ == "__main__":
    demo_forward_pass_on_real_batch()
