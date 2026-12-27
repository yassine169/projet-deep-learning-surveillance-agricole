# Serveur MLflow (UI + API de tracking) pour docker-compose (Tache 6, Partie C). Image
# separee et legere : le paquet "mlflow" complet (necessaire pour l'UI web, contrairement a
# mlflow-skinny utilise par l'API) depend de pyarrow, qui casse le chargement des DLL de
# PyTorch sous Windows (precaution documentee en Tache 4/5) -- mais cette image ne contient
# PAS PyTorch du tout, donc aucun risque, sur Linux comme sur Windows.
FROM python:3.10-slim

RUN pip install --no-cache-dir mlflow==2.17.2

EXPOSE 5000

ENTRYPOINT ["mlflow", "server", "--host", "0.0.0.0", "--port", "5000"]
