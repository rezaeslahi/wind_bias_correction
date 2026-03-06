"""tracking.py

Thin MLflow wrappers to keep main logic readable.
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import mlflow
import os
from sklearn.pipeline import Pipeline


def start_run(experiment_name: str, run_name: Optional[str] = None) -> None:
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    mlflow.set_experiment(experiment_name)
    mlflow.start_run(run_name=run_name)


def end_run() -> None:
    mlflow.end_run()


def log_params(params: Dict[str, Any]) -> None:
    # flatten safe primitive params only
    for k, v in params.items():
        if isinstance(v, (str, int, float, bool)):
            mlflow.log_param(k, v)


def log_metrics(prefix: str, metrics: Dict[str, float]) -> None:
    for k, v in metrics.items():
        mlflow.log_metric(f"{prefix}_{k}", float(v))


def log_text_artifact(text: str, artifact_path: str) -> None:
    tmp = Path("._mlflow_tmp.txt")
    tmp.write_text(text, encoding="utf-8")
    mlflow.log_artifact(tmp.as_posix(), artifact_path=artifact_path)
    tmp.unlink(missing_ok=True)

def log_model(pipe:Pipeline):
    mlflow.sklearn.log_model(
            sk_model=pipe,
            artifact_path="model",
            registered_model_name= "registered_model_name",
    )


def plot_parity(y_true: np.ndarray, y_pred: np.ndarray, title: str) -> plt.Figure:
    fig = plt.figure()
    plt.scatter(y_true, y_pred, alpha=0.3)
    lo = float(min(y_true.min(), y_pred.min()))
    hi = float(max(y_true.max(), y_pred.max()))
    plt.plot([lo, hi], [lo, hi])
    plt.xlabel("Observed ws_obs")
    plt.ylabel("Predicted ws_pred")
    plt.title(title)
    return fig


def plot_residuals(y_true: np.ndarray, y_pred: np.ndarray, title: str) -> plt.Figure:
    fig = plt.figure()
    resid = y_true - y_pred
    plt.hist(resid, bins=50)
    plt.xlabel("Residual (ws_obs - ws_pred)")
    plt.ylabel("Count")
    plt.title(title)
    return fig


def plot_timeseries_window(
    df: pd.DataFrame,
    y_pred: np.ndarray,
    title: str,
    n_points: int = 200,
) -> plt.Figure:
    fig = plt.figure()
    d = df.sort_values("timestamp").tail(n_points)
    idx = d.index.to_numpy()
    plt.plot(d["timestamp"], d["ws_obs"], label="ws_obs")
    plt.plot(d["timestamp"], d["ws_model"], label="ws_model")
    plt.plot(d["timestamp"], y_pred[-len(d):], label="ws_pred")
    plt.xlabel("timestamp")
    plt.ylabel("wind speed (m/s)")
    plt.title(title)
    plt.legend()
    fig.autofmt_xdate()
    return fig


def log_figure(fig: plt.Figure, artifact_path: str, filename: str) -> None:
    out = Path(filename)
    fig.savefig(out.as_posix(), bbox_inches="tight")
    plt.close(fig)
    mlflow.log_artifact(out.as_posix(), artifact_path=artifact_path)
    out.unlink(missing_ok=True)
