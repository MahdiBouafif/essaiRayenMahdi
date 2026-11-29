import numpy as np
import polars as pl

PARLIAMENT_LABELS = {
    "assemblee": "FR National Assembly",
    "senat": "FR Senate",
    "uk_commons": "UK House of Commons",
    "us_congress": "US Congress",
    "italy": "IT Parliament",
}


def mean_ci(df: pl.DataFrame, by: list[str], value: str) -> pl.DataFrame:
    return (
        df.group_by(by)
        .agg(
            pl.col(value).mean().alias("mean"),
            (1.96 * pl.col(value).std() / pl.len().sqrt()).alias("ci95"),
            pl.len().alias("n"),
        )
        .sort(by)
    )


def _one_hot(series: pl.Series, drop: str | None = None) -> tuple[np.ndarray, list[str]]:
    levels = [v for v in sorted(series.unique().to_list()) if v != drop]
    values = series.to_numpy()
    return np.column_stack([(values == v).astype(np.float64) for v in levels]), levels


def adjusted_effects(
    df: pl.DataFrame, value: str, factor: str, controls_categorical: list[str], controls_numeric: list[str],
    reference: str,
) -> pl.DataFrame:
    y = df.get_column(value).to_numpy().astype(np.float64)
    F, levels = _one_hot(df.get_column(factor), drop=reference)

    def fit(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        X = np.column_stack([np.ones(len(y)), X])
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - X @ beta
        XtX_inv = np.linalg.pinv(X.T @ X)
        meat = (X * resid[:, None] ** 2).T @ X
        cov = XtX_inv @ meat @ XtX_inv * len(y) / (len(y) - X.shape[1])
        return beta[1 : 1 + F.shape[1]], np.sqrt(np.diag(cov))[1 : 1 + F.shape[1]]

    raw, raw_se = fit(F)
    blocks = [F]
    for c in controls_categorical:
        blocks.append(_one_hot(df.get_column(c))[0][:, 1:])
    for c in controls_numeric:
        x = df.get_column(c).to_numpy().astype(np.float64)
        blocks.append(((x - x.mean()) / (x.std() + 1e-12))[:, None])
    adj, adj_se = fit(np.column_stack(blocks))
    return pl.DataFrame({
        factor: levels, "raw_effect": raw, "raw_se": raw_se, "adjusted_effect": adj, "adjusted_se": adj_se,
    })
