import os
import json
from typing import TypedDict, List, Dict, Any

import langchain
if not hasattr(langchain, "debug"):
    langchain.debug = False

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

import mlflow
from langsmith import traceable
from langgraph.graph import StateGraph, END

from dotenv import load_dotenv
import os

load_dotenv()

reference_path = os.getenv("REFERENCE_DATA_PATH")
current_path = os.getenv("CURRENT_DATA_PATH")
# ----------------------------
# MLflow setup
# ----------------------------
mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
mlflow.set_experiment(os.getenv("MLFLOW_EXPERIMENT_NAME", "drift_multi_agent"))


# ----------------------------
# Shared graph state
# ----------------------------
class DriftState(TypedDict, total=False):
    reference_path: str
    current_path: str
    reference_df: pd.DataFrame
    current_df: pd.DataFrame
    numeric_cols: List[str]
    psi_results: List[Dict[str, Any]] #  [{"feature": "age", "psi": 0.15, "psi_label": "moderate"},...]
    ks_results: List[Dict[str, Any]]
    final_results: List[Dict[str, Any]]
    summary: Dict[str, Any]


# ----------------------------
# Utility
# ----------------------------
def calculate_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    # 1. Create bins using percentiles from reference data
    """ Bin 1: 0% to 10% percentile
        Bin 2: 10% to 20% percentile
        ...
        Bin 10: 90% to 100% percentile"""
    breakpoints = np.percentile(expected, np.linspace(0, 100, bins + 1))
    
    # 2. Count observations in each bin for both datasets
    expected_counts, _ = np.histogram(expected, bins=breakpoints)
    actual_counts, _ = np.histogram(actual, bins=breakpoints)
    
    # 3. Convert counts to percentages
    expected_perc = expected_counts / len(expected)  # baseline distribution
    actual_perc = actual_counts / len(actual)        # current distribution
    
    # 4. Avoid log(0) by replacing zeros with tiny values
    expected_perc = np.where(expected_perc == 0, 1e-6, expected_perc)
    actual_perc = np.where(actual_perc == 0, 1e-6, actual_perc)
    
    # 5. Calculate PSI
    psi = np.sum((actual_perc - expected_perc) * np.log(actual_perc / expected_perc))
    return float(psi)

def label_psi(psi: float) -> str:
    if psi < 0.10:
        return "low"
    if psi < 0.25:
        return "moderate"
    return "high"


def label_ks(p_value: float, ks_stat: float) -> str:
    if p_value < 0.05 and ks_stat >= 0.10:
        return "high"
    if p_value < 0.05:
        return "moderate"
    return "low"


# ----------------------------
# Agents with LangSmith tracing
# ----------------------------
# Each agent performs a specific task and logs relevant information to MLflow for tracking and analysis.
# reading data, calculating PSI, calculating KS statistics, and summarizing results are separated into different agents for modularity and clarity.

@traceable(name="data_agent")
def data_agent(state: DriftState) -> Dict[str, Any]:
    # read CSV files and validate schemas
    reference = pd.read_csv(state["reference_path"])
    current = pd.read_csv(state["current_path"])

    # Validate schemas
    if list(reference.columns) != list(current.columns):
        raise ValueError("Reference and current schemas do not match")
    # Identify numeric columns for drift analysis (we'll focus on numeric features for PSI and KS tests)
    numeric_cols = reference.select_dtypes(include=[np.number]).columns.tolist()

    # Log relevant information to MLflow for tracking and analysis
    mlflow.log_param("reference_path", state["reference_path"])
    mlflow.log_param("current_path", state["current_path"])
    mlflow.log_param("num_rows_reference", len(reference))
    mlflow.log_param("num_rows_current", len(current))
    mlflow.log_param("numeric_cols", ",".join(numeric_cols))

    return {
        "reference_df": reference,
        "current_df": current,
        "numeric_cols": numeric_cols,
    }

# psi agent will calculate the PSI for each numeric feature and log the results to MLflow. It will also label the drift severity based on the PSI value.
@traceable(name="psi_agent")
def psi_agent(state: DriftState) -> Dict[str, Any]:
    reference = state["reference_df"]
    current = state["current_df"]
    results = []

    for col in state["numeric_cols"]:
        psi = calculate_psi(reference[col].dropna().values, current[col].dropna().values)
        results.append({
            "feature": col,
            "psi": round(psi, 6),
            "psi_label": label_psi(psi),
        })
        mlflow.log_metric(f"psi_{col}", psi)

    return {"psi_results": results}

# ks agent will perform the Kolmogorov-Smirnov test for each numeric feature to assess the statistical significance of the drift. It will log the KS statistic, p-value, and a label indicating the drift severity based on the test results.
@traceable(name="ks_agent")
def ks_agent(state: DriftState) -> Dict[str, Any]:
    reference = state["reference_df"]
    current = state["current_df"]
    results = []

    for col in state["numeric_cols"]:
        ks_stat, p_value = ks_2samp(reference[col].dropna().values, current[col].dropna().values)
        results.append({
            "feature": col,
            "ks_statistic": round(float(ks_stat), 6),
            "p_value": round(float(p_value), 6),
            "ks_label": label_ks(float(p_value), float(ks_stat)),
        })
        mlflow.log_metric(f"ks_{col}", float(ks_stat))
        mlflow.log_metric(f"pvalue_{col}", float(p_value))

    return {"ks_results": results}

# The summary agent will merge the results from the PSI and KS agents, determine an overall drift label for each feature, and log a summary of the drift analysis to MLflow. It will also save the detailed results and summary to files for further analysis.
@traceable(name="summary_agent")
def summary_agent(state: DriftState) -> Dict[str, Any]:
    psi_df = pd.DataFrame(state["psi_results"])
    ks_df = pd.DataFrame(state["ks_results"])

    merged = psi_df.merge(ks_df, on="feature", how="outer")

    def final_label(row: pd.Series) -> str:
        labels = {row.get("psi_label", ""), row.get("ks_label", "")}
        if "high" in labels:
            return "high"
        if "moderate" in labels:
            return "moderate"
        return "low"

    merged["final_drift_label"] = merged.apply(final_label, axis=1)

    summary = {
        "total_features": int(len(merged)),
        "high_drift_features": int((merged["final_drift_label"] == "high").sum()),
        "moderate_drift_features": int((merged["final_drift_label"] == "moderate").sum()),
        "low_drift_features": int((merged["final_drift_label"] == "low").sum()),
    }

    mlflow.log_metric("total_features", summary["total_features"])
    mlflow.log_metric("high_drift_features", summary["high_drift_features"])
    mlflow.log_metric("moderate_drift_features", summary["moderate_drift_features"])
    mlflow.log_metric("low_drift_features", summary["low_drift_features"])

    merged.to_csv("drift_results.csv", index=False)
    with open("drift_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    mlflow.log_artifact("drift_results.csv")
    mlflow.log_artifact("drift_summary.json")

    return {
        "final_results": merged.to_dict(orient="records"),
        "summary": summary,
    }


# ----------------------------
# Build LangGraph
# ----------------------------
builder = StateGraph(DriftState)
builder.add_node("data_agent", data_agent)
builder.add_node("psi_agent", psi_agent)
builder.add_node("ks_agent", ks_agent)
builder.add_node("summary_agent", summary_agent)

builder.set_entry_point("data_agent")
# parallel execution of PSI and KS agents after data loading
builder.add_edge("data_agent", "psi_agent") 
builder.add_edge("data_agent", "ks_agent")
# then summary agent will wait for both PSI and KS results before executing
builder.add_edge("psi_agent", "summary_agent")
builder.add_edge("ks_agent", "summary_agent")
builder.add_edge("summary_agent", END)

# Compile the graph to create an executable pipeline.
# This step checks the graph structure and prepares it for execution.
graph = builder.compile()


# ----------------------------
# Run pipeline
# ----------------------------
if __name__ == "__main__":
    with mlflow.start_run(run_name="langgraph_drift_run", log_system_metrics=True):
        result = graph.invoke({
            "reference_path": "reference_data.csv",
            "current_path": "current_data.csv",
        })

        print("Summary:")
        print(json.dumps(result["summary"], indent=2))