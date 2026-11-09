FROM python:3.10-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

RUN git init -q || true

ENV MLFLOW_DISABLE_AGENT_HINT=1

CMD ["python", "-m", "dvc", "repro"]
