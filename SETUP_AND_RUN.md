# Data Drift Detection System - Setup & Execution Guide

## Project Overview

This is a **multi-agent data drift detection system** using LangGraph for orchestration, with FastAPI as the REST API interface and MLflow for experiment tracking.

### Components:
- **`multi_agents.py`**: Core drift detection pipeline with 4 agents (Data, PSI, KS, Summary)
- **`drift_api.py`**: FastAPI REST API wrapper with Pydantic validation
- **`ploting_all.py`**: Data visualization (reference and current data plots)
- **Data files**: `reference_data.csv`, `current_data.csv`, `drift_metrics.csv`

---

## Architecture Overview

### 1. Multi-Agent Pipeline (`multi_agents.py`)

**4 Specialized Agents:**

1. **Data Agent**
   - Loads reference and current CSV files
   - Validates schemas match
   - Identifies numeric columns for drift analysis
   - Logs parameters to MLflow

2. **PSI Agent** (Population Stability Index)
   - Calculates PSI for each numeric feature
   - Labels drift severity: low (<0.10), moderate (0.10-0.25), high (>0.25)
   - Logs PSI metrics to MLflow

3. **KS Agent** (Kolmogorov-Smirnov Test)
   - Performs statistical significance test
   - Returns KS statistic and p-value
   - Labels based on p-value and KS statistic
   - Logs test results to MLflow

4. **Summary Agent**
   - Merges PSI and KS results
   - Determines final drift label per feature
   - Creates summary statistics
   - Saves results to CSV and JSON
   - Logs artifacts to MLflow

**LangGraph Orchestration:**
```
data_agent 
    ↓
    ├→ psi_agent ─→ summary_agent → END
    └→ ks_agent  ─→ summary_agent → END
```
(PSI and KS agents run in parallel)

---

### 2. FastAPI REST Interface (`drift_api.py`)

**Pydantic Models:**
- `DriftRequest`: Input validation (reference_path, current_path)
- `DriftResult`: Single feature drift metrics
- `DriftSummary`: Aggregate statistics
- `DriftResponse`: Complete API response

**Endpoints:**
- `GET /`: Health check
- `POST /run-drift`: Execute drift detection pipeline

---

## Setup Prerequisites

### Required Software:
- Python 3.8+
- pip or uv (package manager)
- MLflow (for tracking)
- FastAPI & Uvicorn (for API)

### Install Dependencies:
```bash
uv pip install -r requirements.txt
```

Or with pip:
```bash
pip install -r requirements.txt
```

---

## Step-by-Step Execution

### Step 1: Start MLflow Tracking Server

**Why?** MLflow tracks all metrics, parameters, and artifacts from your drift detection runs.

```powershell
mlflow ui
```

**Output:** 
```
[2026-03-18 10:00:00] Uvicorn running on http://127.0.0.1:5000
```

**Access:** Open `http://localhost:5000` in browser to view tracked experiments

---

### Step 2: Start FastAPI Server

**Why?** Exposes the drift detection pipeline as a REST API.

**In a new terminal:**
```bash
uvicorn drift_api:app --reload
```

**Output:**
```
INFO:     Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)
INFO:     Started server process [xxxx]
INFO:     Application startup complete
```

**Access:** `http://localhost:8000`

---

### Step 3: Call the Drift Detection Endpoint

**Choose one method:**

#### Method A: Interactive Swagger UI (Recommended for Testing)

1. Open `http://localhost:8000/docs` in browser
2. Look for `POST /run-drift` endpoint
3. Click "Try it out"
4. (Optional) Modify JSON body:
   ```json
   {
     "reference_path": "reference_data.csv",
     "current_path": "current_data.csv"
   }
   ```
5. Click "Execute"
6. View response with drift results

---

#### Method B: Using curl (PowerShell)

**Basic call (uses defaults):**
```powershell
curl -X POST http://localhost:8000/run-drift `
  -H "Content-Type: application/json" `
  -d '{}'
```

**With custom file paths:**
```powershell
curl -X POST http://localhost:8000/run-drift `
  -H "Content-Type: application/json" `
  -d '{"reference_path": "reference_data.csv", "current_path": "current_data.csv"}'
```

---

#### Method C: Using Python

**Create a test script:**
```python
import requests
import json

response = requests.post(
    'http://localhost:8000/run-drift',
    json={
        "reference_path": "reference_data.csv",
        "current_path": "current_data.csv"
    }
)

print("Status:", response.status_code)
print("Response:")
print(json.dumps(response.json(), indent=2))
```

**Run it:**
```powershell
python test_api.py
```

---

## Expected Response

### Success Response (200 OK):

```json
{
  "status": "success",
  "summary": {
    "total_features": 5,
    "high_drift_features": 1,
    "moderate_drift_features": 2,
    "low_drift_features": 2
  },
  "results": [
    {
      "feature": "age",
      "psi": 0.150000,
      "psi_label": "moderate",
      "ks_statistic": 0.120000,
      "p_value": 0.030000,
      "ks_label": "high",
      "final_drift_label": "high"
    },
    {
      "feature": "income",
      "psi": 0.080000,
      "psi_label": "low",
      "ks_statistic": 0.050000,
      "p_value": 0.150000,
      "ks_label": "low",
      "final_drift_label": "low"
    }
  ]
}
```

---

## Understanding the Results

### PSI (Population Stability Index)
- **Measures:** Distribution shift magnitude
- **Range:** 0 to infinity
- **Labels:**
  - `low`: < 0.10 (no significant drift)
  - `moderate`: 0.10 - 0.25 (some drift)
  - `high`: > 0.25 (significant drift)

### KS Test (Kolmogorov-Smirnov)
- **Measures:** Statistical significance of distribution difference
- **KS Statistic:** Max difference between CDFs (0 to 1)
- **p-value:** Probability distributions are same (0 to 1)
- **Labels:**
  - `low`: p-value > 0.05 (no significant difference)
  - `moderate`: p-value < 0.05 but KS < 0.10
  - `high`: p-value < 0.05 AND KS >= 0.10 (significant difference)

### Final Drift Label
- **Combines** PSI and KS results
- `high`: If either metric shows high drift
- `moderate`: If either metric shows moderate (but not high)
- `low`: Both metrics show low drift

---

## MLflow Dashboard

After running the API, check MLflow for:

1. **Open:** `http://localhost:5000`
2. **Navigate:** Click experiment "drift_multi_agent"
3. **View Metrics:**
   - `psi_*`: PSI values for each feature
   - `ks_*`: KS statistics for each feature
   - `pvalue_*`: P-values for each feature
   - `total_features`, `high_drift_features`, etc.
4. **Artifacts:**
   - `drift_results.csv`: Detailed drift metrics
   - `drift_summary.json`: Summary statistics

---

## Output Files Generated

After running the pipeline:

1. **`drift_results.csv`**: Full drift analysis per feature
2. **`drift_summary.json`**: Summary statistics
3. **MLflow Run**: Tracked in `http://localhost:5000`

---

## Troubleshooting

### Issue: "Module 'multi_agents' not found"
**Solution:** Ensure you're in the project directory and the virtual environment is activated:
```bash
# Linux/Mac
source .venv/bin/activate

# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
```

### Issue: "Connection refused" on localhost:5000
**Solution:** Start MLflow server in a separate terminal:
```powershell
mlflow ui
```

### Issue: "Connection refused" on localhost:8000
**Solution:** Start FastAPI server in a separate terminal:
```powershell
uvicorn drift_api:app --reload
```

### Issue: "File not found: reference_data.csv"
**Solution:** Ensure CSV files are in the same directory as `drift_api.py`

---

## Quick Reference Commands

```powershell
# Terminal 1: MLflow
mlflow ui

# Terminal 2: FastAPI
uvicorn drift_api:app --reload

# Terminal 3: Test API
curl -X POST http://localhost:8000/run-drift -H "Content-Type: application/json" -d '{}'

# View results
# Interactive: http://localhost:8000/docs
# MLflow: http://localhost:5000
```

---

## Architecture Diagram

```
┌─────────────────────────────────────────────────┐
│         FastAPI REST Interface                  │
│  (drift_api.py)                                 │
│  - Pydantic validation                          │
│  - Request/Response models                      │
│  - Auto-generated docs at /docs                 │
└─────────────────────────────────────────────────┘
                      ↓
┌─────────────────────────────────────────────────┐
│       LangGraph Multi-Agent Pipeline            │
│  (multi_agents.py)                              │
│                                                 │
│  Data Agent → PSI Agent ┐                       │
│              KS Agent  ├→ Summary Agent         │
└─────────────────────────────────────────────────┘
                      ↓
┌─────────────────────────────────────────────────┐
│         MLflow Tracking Server                  │
│  (http://localhost:5000)                        │
│  - Metrics tracking                             │
│  - Experiment management                        │
│  - Artifact storage                             │
└─────────────────────────────────────────────────┘
```

---

## Key Technologies

| Component | Purpose |
|-----------|---------|
| **Python 3.8+** | Core language |
| **LangGraph** | Multi-agent orchestration |
| **FastAPI** | REST API framework |
| **Uvicorn** | ASGI server |
| **Pydantic** | Data validation |
| **MLflow** | Experiment tracking |
| **NumPy** | Numerical computations |
| **Pandas** | Data manipulation |
| **SciPy** | Statistical tests |

---

## Next Steps

1. ✅ Start MLflow server
2. ✅ Start FastAPI server
3. ✅ Call `/run-drift` endpoint
4. ✅ View results in response
5. ✅ Check MLflow dashboard for full tracking
6. ✅ Analyze drift metrics per feature
7. ✅ Investigate features with high drift
8. ✅ Plan model retraining if needed

---

**Last Updated:** May 2026
