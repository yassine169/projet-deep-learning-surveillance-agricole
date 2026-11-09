# Image pour executer le pipeline DataOps de maniere reproductible, independamment
# de l'OS hote (evite notamment les soucis Smart App Control specifiques a Windows,
# voir docs/justification_outils.md - absents sous Linux).
FROM python:3.10-slim

WORKDIR /app

# Dependances systeme minimales (rasterio/GDAL embarquent leurs propres libs dans
# les wheels manylinux, mais git est necessaire pour DVC/Git).
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# git est requis par DVC meme en mode local (pour detecter la racine du repo)
RUN git init -q || true

ENV MLFLOW_DISABLE_AGENT_HINT=1

CMD ["python", "-m", "dvc", "repro"]
