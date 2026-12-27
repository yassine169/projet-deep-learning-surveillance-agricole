"""Schemas Pydantic : definissent la forme exacte (noms de champs, types, bornes valides) des
donnees que l'API recoit et renvoie. FastAPI utilise ces classes pour valider automatiquement
chaque requete (si un champ est invalide, l'API renvoie une erreur 422 toute seule, sans qu'on
ait besoin d'ecrire la verification a la main) et pour generer la documentation interactive."""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


class PredictRequest(BaseModel):
    """Les 3 modalites sont toutes optionnelles -- une requete peut en omettre une ou
    plusieurs (Tache 6, Partie B), reproduisant le comportement etudie en Tache 5 D.1."""

    fips: str | None = Field(
        default=None, description="Code FIPS du comte (5 chiffres, ex. '19131'). Absent => comte 'inconnu'."
    )
    avg_temp_nasa: float | None = Field(default=None, ge=-50, le=60, description="Temperature moyenne (degres C)")
    rainfall_mm_nasa: float | None = Field(default=None, ge=0, le=5000, description="Precipitations cumulees (mm)")
    ndvi_04: float | None = Field(default=None, ge=-1, le=1)
    ndvi_05: float | None = Field(default=None, ge=-1, le=1)
    ndvi_06: float | None = Field(default=None, ge=-1, le=1)
    ndvi_07: float | None = Field(default=None, ge=-1, le=1)
    ndvi_08: float | None = Field(default=None, ge=-1, le=1)
    ndvi_09: float | None = Field(default=None, ge=-1, le=1)
    ndvi_10: float | None = Field(default=None, ge=-1, le=1)

    @field_validator("fips")
    @classmethod
    def validate_fips(cls, value: str | None) -> str | None:
        """Verification supplementaire que Pydantic ne sait pas exprimer avec `Field` seul :
        si un code FIPS est fourni, il doit faire exactement 5 chiffres."""
        if value is not None and (len(value) != 5 or not value.isdigit()):
            raise ValueError("fips doit etre une chaine de 5 chiffres (ex. '19131')")
        return value

    def ndvi_by_month(self) -> dict[int, float] | None:
        """Regroupe les 7 champs `ndvi_04`...`ndvi_10` (un par mois) en un seul dictionnaire
        {mois: valeur}, en ne gardant que les mois reellement fournis."""
        values = {
            4: self.ndvi_04, 5: self.ndvi_05, 6: self.ndvi_06, 7: self.ndvi_07,
            8: self.ndvi_08, 9: self.ndvi_09, 10: self.ndvi_10,
        }
        present = {m: v for m, v in values.items() if v is not None}
        return present or None


class PredictResponse(BaseModel):
    """Ce que /predict renvoie : la prediction, son incertitude, et la transparence sur
    quelles modalites ont vraiment ete utilisees pour la calculer."""

    prediction_bu_acre: float
    rmse_95ci_bu_acre: float = Field(description="Demi-largeur de l'IC bootstrap 95% du RMSE (Tache 5, Partie A.2)")
    model_name: str
    model_version: str
    modalities_used: list[str]
    missing_modalities: list[str]
    notes: list[str] = Field(default_factory=list)
    latency_ms: float


class ExplainResponse(BaseModel):
    """Ce que /explain renvoie : la contribution estimee de chaque modalite a la prediction
    (valeurs de Shapley, bonus Tache 6 reutilisant la Tache 5)."""

    prediction_bu_acre: float
    baseline_prediction_bu_acre: float
    shapley_contributions: dict[str, float]
    interaction_residual: float
    interpretation: str
    notes: list[str] = Field(default_factory=list)


class HealthResponse(BaseModel):
    """Ce que /health renvoie : juste de quoi savoir si le service est pret a repondre."""

    status: str
    model_loaded: bool
    model_name: str | None = None
    model_version: str | None = None


class ModelInfoResponse(BaseModel):
    """Ce que /model-info renvoie : la carte d'identite du modele actuellement servi."""

    model_name: str
    model_version: str
    run_id: str
    git_commit: str
    created_at: str
    modalities: list[str]
    reference_metrics: dict[str, float]
    model_card_url: str
