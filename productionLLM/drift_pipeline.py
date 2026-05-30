import os
import json
from typing import TypedDict, List, Dict, Any, Optional

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

import mlflow
from langsmith import traceable
from langgraph.graph import StateGraph, END
from openai import OpenAI

from dotenv import load_dotenv

load_dotenv()

reference_path = os.getenv("REFERENCE_DATA_PATH")
current_path = os.getenv("CURRENT_DATA_PATH")

# ----------------------------
# MLflow setup
# ----------------------------
mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
mlflow.set_experiment(os.getenv("MLFLOW_EXPERIMENT_NAME", "drift_multi_agent"))

# ----------------------------
# OpenAI client
# ----------------------------
openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


# ----------------------------
# Shared graph state
# ----------------------------
class DriftState(TypedDict, total=False):
    reference_path: str
    current_path: str
    reference_df: pd.DataFrame
    current_df: pd.DataFrame
    numeric_cols: List[str]
    psi_results: List[Dict[str, Any]]
    ks_results: List[Dict[str, Any]]
    final_results: List[Dict[str, Any]]
    summary: Dict[str, Any]
    explanation: Optional[str]


# ----------------------------
# Utility
# ----------------------------
def calculate_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    breakpoints = np.percentile(expected, np.linspace(0, 100, bins + 1))
    breakpoints = np.unique(breakpoints)

    if len(breakpoints) < 3:
        return 0.0

    expected_counts, _ = np.histogram(expected, bins=breakpoints)
    actual_counts, _ = np.histogram(actual, bins=breakpoints)

    expected_perc = expected_counts / len(expected)
    actual_perc = actual_counts / len(actual)

    expected_perc = np.where(expected_perc == 0, 1e-6, expected_perc)
    actual_perc = np.where(actual_perc == 0, 1e-6, actual_perc)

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
# Agents
# ----------------------------
@traceable(name="data_agent")
def data_agent(state: DriftState) -> Dict[str, Any]:
    reference = pd.read_csv(state["reference_path"])
    current = pd.read_csv(state["current_path"])

    if list(reference.columns) != list(current.columns):
        raise ValueError("Reference and current schemas do not match")

    numeric_cols = reference.select_dtypes(include=[np.number]).columns.tolist()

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


@traceable(name="explanation_agent")
def explanation_agent(state: DriftState) -> Dict[str, Any]:
    summary = state["summary"]
    final_results = state["final_results"]

    # Build a compact feature list for the prompt
    high = [r["feature"] for r in final_results if r.get("final_drift_label") == "high"]
    moderate = [r["feature"] for r in final_results if r.get("final_drift_label") == "moderate"]
    low = [r["feature"] for r in final_results if r.get("final_drift_label") == "low"]

    prompt = f"""You are a machine learning monitoring expert. A drift detection pipeline has finished analyzing a dataset.

Here are the results:
- Total features analyzed: {summary["total_features"]}
- High drift features ({len(high)}): {", ".join(high) if high else "none"}
- Moderate drift features ({len(moderate)}): {", ".join(moderate) if moderate else "none"}
- Low drift features ({len(low)}): {", ".join(low) if low else "none"}

Write a concise, high-level plain-English summary (3-5 sentences) for a non-technical stakeholder explaining:
1. The overall drift health of the dataset
2. Which areas need attention and why
3. Whether immediate action is recommended

Be direct and avoid statistical jargon."""

    response = openai_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "You are a concise ML monitoring assistant."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.3,
        max_tokens=300,
    )

    explanation = response.choices[0].message.content.strip()

    # Log explanation as MLflow artifact
    with open("drift_explanation.txt", "w", encoding="utf-8") as f:
        f.write(explanation)
    mlflow.log_artifact("drift_explanation.txt")
    mlflow.log_param("explanation_model", "gpt-4o-mini")

    return {"explanation": explanation}


# ----------------------------
# Build LangGraph
# ----------------------------
builder = StateGraph(DriftState)
builder.add_node("data_agent", data_agent)
builder.add_node("psi_agent", psi_agent)
builder.add_node("ks_agent", ks_agent)
builder.add_node("summary_agent", summary_agent)
builder.add_node("explanation_agent", explanation_agent)

builder.set_entry_point("data_agent")
builder.add_edge("data_agent", "psi_agent")
builder.add_edge("data_agent", "ks_agent")
builder.add_edge("psi_agent", "summary_agent")
builder.add_edge("ks_agent", "summary_agent")
builder.add_edge("summary_agent", "explanation_agent")
builder.add_edge("explanation_agent", END)

graph = builder.compile()


# ----------------------------
# Run pipeline
# ----------------------------
if __name__ == "__main__":
    with mlflow.start_run(run_name="langgraph_drift_run"):
        result = graph.invoke({
            "reference_path": "data/reference_data.csv",
            "current_path": "data/current_data.csv",
        })

        print("Summary:")
        print(json.dumps(result["summary"], indent=2))
        print("\nExplanation:")
        print(result["explanation"])
