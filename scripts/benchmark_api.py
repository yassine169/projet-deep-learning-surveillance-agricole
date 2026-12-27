"""Tache 6, Partie B : mesure la performance reelle de l'API (/predict) en conditions
de charge simples. Envoie une requete de test repetee, d'abord une par une (pour
calculer les latences p50/p95), puis en parallele (pour mesurer le debit/throughput).
Pas de dependance externe (type Locust) : juste des threads Python standards.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

# Exemple de requete valide (les 3 modalites presentes) utilisee pour tous les appels du benchmark
SAMPLE_PAYLOAD = {
    "fips": "19131",
    "avg_temp_nasa": 11.37,
    "rainfall_mm_nasa": 729.81,
    "ndvi_04": 0.389, "ndvi_05": 0.412, "ndvi_06": 0.537, "ndvi_07": 0.412,
    "ndvi_08": 0.535, "ndvi_09": 0.441, "ndvi_10": 0.502,
}


def _one_request(base_url: str) -> float:
    """Envoie une requete /predict et renvoie le temps de reponse en millisecondes."""
    t0 = time.perf_counter()
    resp = requests.post(f"{base_url}/predict", json=SAMPLE_PAYLOAD, timeout=10)
    resp.raise_for_status()  # leve une erreur si l'API renvoie un code HTTP d'echec
    return (time.perf_counter() - t0) * 1000


def run(base_url: str, n_sequential: int, n_concurrent: int, concurrency: int) -> dict:
    """Tache 6, Partie B : latence p50/p95 (sequentiel) + debit sous charge legere
    (concurrent.futures, pas de dependance Locust supplementaire -- "script simple")."""
    # Phase 1 : requetes l'une apres l'autre, pour mesurer la latence "pure" (sans concurrence)
    sequential_latencies = [_one_request(base_url) for _ in range(n_sequential)]
    sequential_latencies.sort()  # necessaire pour pouvoir lire les percentiles (p50/p95) par position

    # Phase 2 : beaucoup de requetes envoyees en parallele, pour mesurer le debit (requetes/seconde)
    t_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        list(executor.map(lambda _: _one_request(base_url), range(n_concurrent)))
    total_s = time.perf_counter() - t_start

    def pct(values: list[float], p: float) -> float:
        """Renvoie le p-ieme percentile d'une liste DEJA TRIEE (ex. p=0.5 -> mediane)."""
        return round(values[int(len(values) * p)], 3)

    return {
        "base_url": base_url,
        "sequential": {
            "n": n_sequential,
            "p50_ms": pct(sequential_latencies, 0.50),
            "p95_ms": pct(sequential_latencies, 0.95),
            "mean_ms": round(sum(sequential_latencies) / len(sequential_latencies), 3),
        },
        "concurrent_load": {
            "n_requests": n_concurrent,
            "concurrency": concurrency,
            "total_s": round(total_s, 3),
            "throughput_req_per_s": round(n_concurrent / total_s, 2),
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8099")
    parser.add_argument("--n-sequential", type=int, default=60)
    parser.add_argument("--n-concurrent", type=int, default=100)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--out", default="reports/api_performance.json")
    args = parser.parse_args()

    results = run(args.base_url, args.n_sequential, args.n_concurrent, args.concurrency)
    Path(args.out).write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(results, indent=2, ensure_ascii=False))
