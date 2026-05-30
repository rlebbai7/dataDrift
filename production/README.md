# Drift Detection Service
### Container Packaging & Operations Guide
> Multi-Agent PSI + KS Drift Pipeline | FastAPI | MLflow | LangGraph

---

## 1. Architecture Overview

The system is two Python modules packaged as a single Docker image, with MLflow running as a companion container for experiment tracking.

| Component | Technology | Purpose |
|---|---|---|
| `drift_api` | FastAPI | REST API exposing `POST /run-drift` and `GET /` health endpoints |
| `drift_pipeline` | LangGraph | 4-node agentic graph: `data_agent → psi_agent + ks_agent → summary_agent` |
| `MLflow` | MLflow Server | Experiment tracking, metric logging and artifact storage for each run |

---

## 2. Prerequisites

- Docker Desktop >= 24 (or Docker Engine + Docker Compose V2)
- Python 3.11+ *(only needed if running the pipeline locally, outside Docker)*
- LangSmith account *(optional — for agent tracing)*
- At least 2 GB free disk space for the image and MLflow artifacts

---

## 3. Project Layout

```
drift-detection/
  drift_api.py            # FastAPI application
  drift_pipeline.py       # LangGraph multi-agent pipeline
  requirements.txt        # Python dependencies
  Dockerfile              # Container image definition
  docker-compose.yml      # Orchestration (API + MLflow)
  .env.example            # Environment variable template
  .env                    # Your local config (not committed to git)
  data/
    reference_data.csv    # Baseline dataset
    current_data.csv      # Dataset to evaluate for drift
```

---

## 4. Configuration

### 4.1 Create your `.env` file

```bash
cp .env.example .env
```

### 4.2 Environment Variables Reference

| Variable | Default | Description |
|---|---|---|
| `MLFLOW_TRACKING_URI` | `http://localhost:5000` | MLflow server URL. Overridden to `http://mlflow:5000` inside Docker. |
| `MLFLOW_EXPERIMENT_NAME` | `drift_detection` | Name of the MLflow experiment for grouping runs. |
| `LANGCHAIN_TRACING_V2` | `true` | Enables LangSmith tracing. Set to `false` to disable. |
| `LANGCHAIN_API_KEY` | *(your key)* | LangSmith API key. Leave blank if tracing is disabled. |
| `LANGCHAIN_PROJECT` | `drift-detection` | LangSmith project name for grouping traces. |
| `REFERENCE_DATA_PATH` | `data/reference_data.csv` | Used only when running the pipeline directly (not via API). |
| `CURRENT_DATA_PATH` | `data/current_data.csv` | Used only when running the pipeline directly (not via API). |

---

## 5. Building the Docker Image

### 5.1 Build with Docker Compose *(recommended)*

```bash
docker compose build
```

### 5.2 Build the image manually

```bash
docker build -t drift-detection:latest .
```

### 5.3 Tag and push to a registry *(optional)*

```bash
docker tag drift-detection:latest your-registry/drift-detection:1.0.0
docker push your-registry/drift-detection:1.0.0
```

---

## 6. Running the Service

### 6.1 Start all services

This starts the drift API and MLflow together. MLflow must be healthy before the API starts.

```bash
docker compose up -d
```

Verify both containers are running:

```bash
docker compose ps
```

### 6.2 Place your data files

The `data/` directory on your host is mounted read-only into the container at `/app/data`. Place your CSV files there before making a request:

```bash
mkdir -p data
cp /path/to/your/reference_data.csv data/
cp /path/to/your/current_data.csv   data/
```

### 6.3 Trigger a drift run

```bash
curl -X POST http://localhost:8000/api/v1/drift/detect \
  -H "Content-Type: application/json" \
  -d '{"reference_path":"data/reference_data.csv","current_path":"data/current_data.csv"}'
```

Open `http://localhost:8000/api/docs` for the interactive Swagger UI.

### 6.4 Check API health

```bash
curl http://localhost:8000/health
curl http://localhost:8000/ready
```

### 6.5 Open the MLflow UI

Navigate to **http://localhost:5000** to view experiment runs, PSI/KS metrics, and downloaded artifacts.

---

## 7. API Reference

### `GET /health`

Liveness probe. Returns `{"status": "ok", "version": "1.0.0", ...}` when the process is up.

### `GET /ready`

Readiness probe. Returns `{"status": "ready"}` only when MLflow is reachable. Returns 503 otherwise.

---

### `POST /api/v1/drift/detect`

Runs the full multi-agent drift detection pipeline and returns results.

**Request body:**

```json
{
  "reference_path": "data/reference_data.csv",
  "current_path":   "data/current_data.csv"
}
```

**Response body:**

```json
{
  "status": "success",
  "summary": {
    "total_features": 10,
    "high_drift_features": 2,
    "moderate_drift_features": 3,
    "low_drift_features": 5
  },
  "results": [
    {
      "feature": "age",
      "psi": 0.31,
      "psi_label": "high",
      "ks_statistic": 0.18,
      "p_value": 0.001,
      "ks_label": "high",
      "final_drift_label": "high"
    }
  ]
}
```

**Drift label thresholds:**

| Metric | Low | Moderate | High |
|---|---|---|---|
| PSI | < 0.10 | 0.10 – 0.25 | > 0.25 |
| KS | p ≥ 0.05 | p < 0.05, stat < 0.10 | p < 0.05, stat ≥ 0.10 |
| Final | Both low | Either moderate | Either high |

---

## 8. Stopping & Cleanup

Stop containers without removing data:

```bash
docker compose down
```

Stop and remove all data volumes *(wipes MLflow experiments)*:

```bash
docker compose down -v
```

Remove the built image:

```bash
docker rmi drift-detection:latest
```

---

## 9. Troubleshooting

| Symptom | Fix |
|---|---|
| `drift_api` exits immediately on startup | MLflow container is not healthy yet. Run `docker compose logs mlflow` to inspect. |
| `FileNotFoundError` on CSV path | Ensure the `data/` directory exists on the host and CSV files are present before calling `/run-drift`. |
| `ValueError: schemas do not match` | Reference and current CSVs must have identical column names and order. |
| Port 5000 already in use | Edit `docker-compose.yml` and change the host port from `5000:5000` to e.g. `5001:5000`. |
| LangSmith traces not appearing | Verify `LANGCHAIN_API_KEY` is set in `.env` and `LANGCHAIN_TRACING_V2=true`. Check `LANGCHAIN_PROJECT` matches your LangSmith project. |