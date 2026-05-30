from fastapi import FastAPI, APIRouter, HTTPException, status
from fastapi.responses import JSONResponse
from dotenv import load_dotenv
from pydantic import BaseModel
from typing import Optional, List
import mlflow
import os
import time

from drift_pipeline import graph

load_dotenv()

# ----------------------------
# App & Router setup
# ----------------------------
app = FastAPI(
    title="Drift Detection API",
    description="Multi-agent feature drift detection using PSI and KS statistical tests.",
    version="1.0.0",
    docs_url="/api/docs",
    redoc_url="/api/redoc",
    openapi_url="/api/openapi.json",
)

# Create an API router for drift detection endpoints, prefixed with /api/v1/drift
router = APIRouter(prefix="/api/v1/drift", tags=["Drift Detection"])

mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
mlflow.set_experiment(os.getenv("MLFLOW_EXPERIMENT_NAME", "drift_detection"))


# ----------------------------
# Schemas
# ----------------------------
# input schema for drift detection request
class DriftRequest(BaseModel):
    reference_path: Optional[str] = "data/reference_data.csv"
    current_path: Optional[str] = "data/current_data.csv"

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "reference_path": "data/reference_data.csv",
                    "current_path": "data/current_data.csv",
                }
            ]
        }
    }

# output schema for individual feature drift results
class DriftResult(BaseModel):
    feature: str
    psi: Optional[float] = None
    psi_label: Optional[str] = None
    ks_statistic: Optional[float] = None
    p_value: Optional[float] = None
    ks_label: Optional[str] = None
    final_drift_label: Optional[str] = None

# aggregate summary of drift results across all features
class DriftSummary(BaseModel):
    total_features: int
    high_drift_features: int
    moderate_drift_features: int
    low_drift_features: int

# overall response/output schema for drift detection endpoint
class DriftResponse(BaseModel):
    status: str
    run_id: Optional[str] = None
    duration_seconds: Optional[float] = None
    summary: DriftSummary
    results: List[DriftResult]

# health check response schema
class HealthResponse(BaseModel):
    status: str
    version: str
    mlflow_tracking_uri: str


# ----------------------------
# Health endpoints (root level)
# ----------------------------
@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["Health"],
    summary="Liveness probe",
    description="Returns service status, version, and MLflow URI. Use for liveness checks.",
)
def health():
    return {
        "status": "ok",
        "version": "1.0.0",
        "mlflow_tracking_uri": os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"),
    }


@app.get(
    "/ready",
    tags=["Health"],
    summary="Readiness probe",
    description="Checks that MLflow is reachable before confirming readiness.",
)
def ready():
    try:
        mlflow.search_experiments()
        return {"status": "ready"}
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"MLflow not reachable: {str(e)}",
        )


# ----------------------------
# Drift endpoints
# ----------------------------
@router.post(
    "/detect",
    response_model=DriftResponse,
    status_code=status.HTTP_200_OK,
    summary="Run drift detection",
    description=(
        "Runs the full multi-agent drift detection pipeline (PSI + KS) "
        "against the provided reference and current datasets. "
        "Logs all metrics and artifacts to MLflow."
    ),
)
def detect_drift(request: DriftRequest):
    start = time.perf_counter()
    try:
        with mlflow.start_run() as run:
            result = graph.invoke({
                "reference_path": request.reference_path,
                "current_path": request.current_path,
            })
            duration = round(time.perf_counter() - start, 3)
            return {
                "status": "success",
                "run_id": run.info.run_id,
                "duration_seconds": duration,
                "summary": result["summary"],
                "results": result["final_results"],
            }
    except FileNotFoundError as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Data file not found: {str(e)}",
        )
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(e),
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Pipeline error: {str(e)}",
        )


# ----------------------------
# Register router
# ----------------------------
app.include_router(router)
