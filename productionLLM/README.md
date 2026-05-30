# productionLLM — Drift Detection with LLM Explanation

This extends the [production Docker version](../production/README.md) with a fifth agent: an **explanation agent** that uses GPT-4o-mini to write a concise plain-English summary of the drift results for non-technical stakeholders.

---

## What's different from `production/`

| Feature | production | productionLLM |
|---|---|---|
| Agents | 4 (data, psi, ks, summary) | 5 — adds `explanation_agent` |
| API response | Metrics + labels | Metrics + labels + `explanation` field |
| LLM | None | OpenAI `gpt-4o-mini` |
| Extra dependency | — | `openai` |
| Extra env var | — | `OPENAI_API_KEY` |

---

## Project structure

```
productionLLM/
├── drift_pipeline.py   # Same as production + explanation_agent
├── drift_api.py        # Same API, response includes explanation field
├── requirements.txt    # Adds openai==1.51.0
└── .env.example
```

---

## What the explanation agent does

After the summary agent finishes, the explanation agent:

1. Builds a prompt listing high / moderate / low drift features
2. Calls `gpt-4o-mini` to produce a 3–5 sentence plain-English summary
3. Saves the explanation to `drift_explanation.txt` and logs it as an MLflow artifact
4. Returns it in the API response under the `explanation` field

Example output:
```
The dataset shows significant drift across 2 of 4 features analyzed. The 'age'
and 'income' distributions have shifted substantially, suggesting the population
being scored has changed compared to when the model was trained. The 'transactions'
feature shows moderate drift and should be monitored. Immediate review of the age
and income features is recommended before the next model scoring run.
```

---

## Quick start

### 1. Set up environment

```bash
cp .env.example .env
# Required: set OPENAI_API_KEY
# Optional: set LANGCHAIN_API_KEY for LangSmith tracing
```

### 2. Install and run locally

```bash
pip install -r requirements.txt

# Terminal 1
mlflow ui

# Terminal 2
uvicorn drift_api:app --reload
```

### 3. Run drift detection

```bash
curl -X POST http://localhost:8000/api/v1/drift/detect \
  -H "Content-Type: application/json" \
  -d '{"reference_path": "data/reference_data.csv", "current_path": "data/current_data.csv"}'
```

The response will include an `explanation` field alongside the standard metrics.

> **Note:** This version does not include a Dockerfile/docker-compose — use the [production](../production/) setup as a base and add the `openai` package and `OPENAI_API_KEY` env var to extend it.

---

## Required environment variables

| Variable | Required | Description |
|---|---|---|
| `OPENAI_API_KEY` | Yes | Your OpenAI API key |
| `MLFLOW_TRACKING_URI` | No | Defaults to `http://localhost:5000` |
| `LANGCHAIN_API_KEY` | No | LangSmith tracing (optional) |

---

## Next steps to build on this

- Swap `gpt-4o-mini` for a local model (Ollama, vLLM) to avoid API costs
- Add a `recommendation_agent` that suggests whether to retrain based on drift severity
- Cache the explanation and only call the LLM when drift labels change between runs
- Stream the explanation back to the client via SSE
