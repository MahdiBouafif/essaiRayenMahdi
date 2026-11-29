import numpy as np

from .config import TARGETS


def ccc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    t, p = np.asarray(y_true, dtype=np.float64), np.asarray(y_pred, dtype=np.float64)
    cov = np.mean((t - t.mean()) * (p - p.mean()))
    return float(2 * cov / (t.var() + p.var() + (t.mean() - p.mean()) ** 2))


def report(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    out = {}
    for j, name in enumerate(TARGETS):
        t, p = y_true[:, j], y_pred[:, j]
        err = p - t
        short = name.split("_")[0]
        out[f"{short}_rmse"] = float(np.sqrt(np.mean(err**2)))
        out[f"{short}_mae"] = float(np.mean(np.abs(err)))
        out[f"{short}_r2"] = float(1 - np.sum(err**2) / np.sum((t - t.mean()) ** 2))
        out[f"{short}_pearson"] = float(np.corrcoef(t, p)[0, 1])
        out[f"{short}_ccc"] = ccc(t, p)
    out["mean_rmse"] = float(np.mean([out[f"{n.split('_')[0]}_rmse"] for n in TARGETS]))
    out["mean_ccc"] = float(np.mean([out[f"{n.split('_')[0]}_ccc"] for n in TARGETS]))
    return out


def format_report(scores: dict[str, float]) -> str:
    return "  ".join(f"{k}={v:.4f}" for k, v in scores.items())


def report_by_group(y_true: np.ndarray, y_pred: np.ndarray, groups) -> dict[str, dict[str, float]]:
    groups = np.asarray(groups)
    return {str(g): report(y_true[groups == g], y_pred[groups == g]) for g in np.unique(groups)}
