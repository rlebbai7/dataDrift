# Data Drift Detection Agent

A simple, working starting point for building a **multi-agent data drift detection system**. This project is intentionally kept minimal so you can understand the fundamentals and build on top of them.

> **This is a foundation, not a production system.** The goal is to show how the pieces fit together — PSI, KS tests, LangGraph orchestration, MLflow tracking, and a FastAPI interface — in clean, readable code you can extend.

---

## What it does

Detects statistical drift between a **reference dataset** (baseline) and a **current dataset** (new data) using two complementary metrics:

- **PSI** (Population Stability Index) — measures the magnitude of distribution shift
- **KS Test** (Kolmogorov-Smirnov) — tests statistical significance of the shift

Results are logged to MLflow and exposed via a REST API.

---

## Architecture

```
FastAPI REST Interface  (drift_api.py)
         |
         v
LangGraph Multi-Agent Pipeline  (drift_pipeline.py)
         |
   +-----+-----+
   |           |
   v           v
PSI Agent   KS Agent    (run in parallel)
   |           |
   +-----+-----+
         |
         v
   Summary Agent
         |
         v
MLflow Tracking Server
```

**4 agents in the pipeline:**

| Agent | Role |
|---|---|
| `data_agent` | Loads CSVs, validates schemas, identifies numeric columns |
| `psi_agent` | Calculates Population Stability Index per feature |
| `ks_agent` | Runs Kolmogorov-Smirnov test per feature |
| `summary_agent` | Merges results, assigns final drift labels, saves outputs |

---

## Project structure

```
dataDrift/
├── drift_pipeline.py    # LangGraph agent pipeline (core logic)
├── drift_api.py         # FastAPI wrapper exposing the pipeline as REST
├── simulateData.py      # Generates synthetic reference + current datasets
├── ploting_all.py       # Visualises distribution drift
├── requirements.txt
├── .env.example         # Copy to .env and fill in your keys
└── SETUP_AND_RUN.md     # Step-by-step run guide
```

---

## Quick start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
# Edit .env — add your LangSmith API key if you want tracing
```

### 3. Generate sample data

```bash
python simulateData.py
```

This creates `reference_data.csv` and `current_data.csv` with synthetic drift baked in.

### 4. Run the pipeline directly

```bash
python drift_pipeline.py
```

### 5. Or run via the API

**Terminal 1 — MLflow tracking server:**
```bash
mlflow ui
```

**Terminal 2 — FastAPI server:**
```bash
uvicorn drift_api:app --reload
```

**Terminal 3 — call the endpoint:**
```bash
curl -X POST http://localhost:8000/run-drift \
  -H "Content-Type: application/json" \
  -d '{"reference_path": "reference_data.csv", "current_path": "current_data.csv"}'
```

Or open `http://localhost:8000/docs` for the interactive Swagger UI.

---

## Drift labels

### PSI
| Value | Label | Meaning |
|---|---|---|
| < 0.10 | low | No significant shift |
| 0.10 – 0.25 | moderate | Some shift, monitor |
| > 0.25 | high | Significant shift, investigate |

### KS Test
| Condition | Label |
|---|---|
| p-value > 0.05 | low |
| p-value < 0.05, KS < 0.10 | moderate |
| p-value < 0.05, KS >= 0.10 | high |

The **final drift label** per feature is the worst of PSI and KS labels.

---

## The three tiers in this repo

This repo contains three progressively more complete versions. Start here and move up when you're ready.

| Folder | Level | What it adds |
|---|---|---|
| *(root)* | Starter | Simple pipeline, no Docker, quick to run locally |
| [`production/`](production/README.md) | Production | Docker + docker-compose, API versioning, health probes, typed errors |
| [`productionLLM/`](productionLLM/README.md) | Production + LLM | Adds a GPT-4o-mini explanation agent for plain-English drift summaries |

---

## Where to go from here (beyond this repo)

This project covers the basics. Some natural next steps to build on:

- **More drift metrics** — chi-squared for categorical features, Jensen-Shannon divergence, Wasserstein distance
- **Alerting** — trigger alerts (email, Slack, PagerDuty) when high drift is detected
- **Scheduling** — run drift checks automatically on a cron or event-driven trigger
- **Real data connectors** — swap the CSV reader for a database, S3, or feature store
- **Model performance tracking** — correlate drift with downstream model accuracy
- **Dockerise** — containerise the API and MLflow server for deployment
- **More agents** — add a retraining-trigger agent, a report-generation agent, etc.

---

## Tech stack

| Tool | Purpose |
|---|---|
| Python 3.8+ | Core language |
| LangGraph | Multi-agent orchestration |
| LangSmith | Agent tracing and observability |
| FastAPI | REST API |
| MLflow | Experiment tracking |
| NumPy / Pandas / SciPy | Data and statistics |
| Matplotlib / Seaborn | Visualisation |

---

## License

MIT
