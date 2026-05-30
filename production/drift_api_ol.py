from fastapi import FastAPI
from dotenv import load_dotenv
from pydantic import BaseModel
from typing import Optional, List, Any
import mlflow
import os

from drift_pipeline import graph

load_dotenv()

class DriftRequest(BaseModel):
    reference_path: Optional[str] = "reference_data.csv"
    current_path: Optional[str] = "current_data.csv"

class DriftResult(BaseModel):
    feature: str
    psi: Optional[float] = None
    psi_label: Optional[str] = None
    ks_statistic: Optional[float] = None
    p_value: Optional[float] = None
    ks_label: Optional[str] = None
    final_drift_label: Optional[str] = None

class DriftSummary(BaseModel):
    total_features: int
    high_drift_features: int
    moderate_drift_features: int
    low_drift_features: int

class DriftResponse(BaseModel):
    status: str
    summary: DriftSummary
    results: List[DriftResult]

app = FastAPI(title="Drift Detection API")

mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
mlflow.set_experiment(os.getenv("MLFLOW_EXPERIMENT_NAME", "drift_detection"))


@app.get("/")
def health():
    return {"status": "ok"}


@app.post("/run-drift")
def run_drift(request: DriftRequest) -> Any:
    try:
        with mlflow.start_run(log_system_metrics=True):
            result = graph.invoke({
                "reference_path": request.reference_path,
                "current_path": request.current_path,
            })
            return {
                "status": "success",
                "summary": result["summary"],
                "results": result["final_results"]
            }
    except Exception as e:
        return {
            "status": "error",
            "message": str(e)
        }