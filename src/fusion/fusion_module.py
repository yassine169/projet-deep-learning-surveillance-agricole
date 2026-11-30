from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.common.config import load_params

NDVI_MONTHS = [4, 5, 6, 7, 8, 9, 10]
WEATHER_COLUMNS = ["avg_temp_nasa", "rainfall_mm_nasa"]
NDVI_COLUMNS = [f"ndvi_{m:02d}" for m in NDVI_MONTHS]


class FiLMGenerator(nn.Module):

    def __init__(self, cond_dim: int, out_dim: int) -> None:
        super().__init__()
        self.net = nn.Linear(cond_dim, 2 * out_dim)
        self.out_dim = out_dim

    def forward(self, cond: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        gamma_beta = self.net(cond)
        gamma, beta = gamma_beta[:, : self.out_dim], gamma_beta[:, self.out_dim :]
        return gamma, beta


class FusionModule(nn.Module):
    """Module de fusion conditionne par le comte (fips).

    Avec un seul type de culture (mais) et un seul Etat (Iowa), il n'y a plus de variable
    "crop"/"country" a utiliser comme condition categorielle (voir docs/partie_B_fusion.md,
    section mise a jour). Le comte (fips) devient la variable de conditionnement : hypothese
    de travail (sol/microclimat differents par comte) a valider une fois de vraies donnees
    collectees -- pas encore mesuree empiriquement, contrairement a l'ancienne version.
    """

    def __init__(
        self,
        n_counties: int,
        n_weather_features: int,
        n_ndvi_features: int,
        county_emb_dim: int = 8,
        weather_hidden_dim: int = 16,
        ndvi_hidden_dim: int = 16,
    ) -> None:
        super().__init__()
        self.county_embedding = nn.Embedding(n_counties, county_emb_dim)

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

        cond_dim = county_emb_dim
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
        county_idx: torch.Tensor,
        x_weather: torch.Tensor,
        x_ndvi: torch.Tensor,
        mask_weather: torch.Tensor | None = None,
        mask_ndvi: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch_size = county_idx.shape[0]
        if mask_weather is None:
            mask_weather = torch.ones(batch_size, 1, device=county_idx.device)
        if mask_ndvi is None:
            mask_ndvi = torch.ones(batch_size, 1, device=county_idx.device)

        cond = self.county_embedding(county_idx)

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


def build_batch_from_dataframe(df: pd.DataFrame, fips_to_idx: dict) -> dict[str, torch.Tensor]:
    ndvi_cols_present = [c for c in NDVI_COLUMNS if c in df.columns]
    df_ndvi = df[ndvi_cols_present].fillna(0.0)
    return {
        "county_idx": torch.tensor(df["fips"].map(fips_to_idx).values, dtype=torch.long),
        "x_weather": torch.tensor(df[WEATHER_COLUMNS].values, dtype=torch.float32),
        "x_ndvi": torch.tensor(df_ndvi.values, dtype=torch.float32),
        "y": torch.tensor(df["yield_bu_ac"].values, dtype=torch.float32),
    }


def demo_forward_pass_on_real_batch() -> None:
    params = load_params()
    df_train = pd.read_csv(params["paths"]["train_csv"], dtype={"fips": str})

    counties = sorted(df_train["fips"].unique())
    fips_to_idx = {c: i for i, c in enumerate(counties)}

    n = min(32, len(df_train))
    batch_df = df_train.sample(n=n, random_state=params["seed"])
    batch = build_batch_from_dataframe(batch_df, fips_to_idx)

    model = FusionModule(
        n_counties=len(counties),
        n_weather_features=len(WEATHER_COLUMNS),
        n_ndvi_features=batch["x_ndvi"].shape[1],
    )
    model.eval()
    with torch.no_grad():
        y_hat = model(batch["county_idx"], batch["x_weather"], batch["x_ndvi"])

    print(f"Batch reel : {len(batch_df)} lignes issues de {params['paths']['train_csv']}")
    print(f"y_hat.shape = {tuple(y_hat.shape)} (attendu : ({len(batch_df)},))")
    print(f"y_hat[:5] = {y_hat[:5].tolist()}")
    print(f"NaN presents : {torch.isnan(y_hat).any().item()}")


if __name__ == "__main__":
    demo_forward_pass_on_real_batch()
