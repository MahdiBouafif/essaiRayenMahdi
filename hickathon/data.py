from pathlib import Path

import numpy as np
import polars as pl

from .config import DATA_DIR, DATE, ID, META_COLS, RAW_FILES, SOURCE, TARGETS


def _cached(csv_path: Path) -> pl.DataFrame:
    parquet_path = csv_path.with_suffix(".parquet")
    if parquet_path.exists() and parquet_path.stat().st_mtime >= csv_path.stat().st_mtime:
        return pl.read_parquet(parquet_path)
    df = pl.read_csv(csv_path, infer_schema_length=20000)
    df.write_parquet(parquet_path)
    return df


def load(split: str, n_rows: int | None = None, data_dir: Path = DATA_DIR) -> pl.DataFrame:
    df = _cached(Path(data_dir) / RAW_FILES[split])
    if n_rows is not None:
        df = df.head(n_rows)
    return df


def load_targets(path: Path, ids: pl.Series) -> np.ndarray:
    y = pl.read_csv(path).select(ID, *TARGETS)
    aligned = pl.DataFrame({ID: ids}).join(y, on=ID, how="left", maintain_order="left")
    if aligned.select(pl.any_horizontal(pl.col(TARGETS).is_null()).any()).item():
        raise ValueError(f"{path}: some ids have no target")
    return aligned.select(TARGETS).to_numpy().astype(np.float32)


def add_calendar(df: pl.DataFrame) -> pl.DataFrame:
    d = pl.col(DATE).str.to_date(strict=False)
    return df.with_columns(
        d.dt.year().alias("year"),
        d.dt.month().alias("month"),
        (d.dt.year() + (d.dt.ordinal_day() - 1) / 365.25).alias("year_frac"),
    )


def feature_columns(df: pl.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in META_COLS and df.schema[c].is_numeric()]


def sources(df: pl.DataFrame) -> list[str]:
    return sorted(df.get_column(SOURCE).unique().to_list())


__all__ = ["load", "load_targets", "add_calendar", "feature_columns", "sources", "ID"]


def write_submission(ids: pl.Series, pred: np.ndarray, path: Path) -> None:
    out = pl.DataFrame({ID: ids, TARGETS[0]: pred[:, 0], TARGETS[1]: pred[:, 1]})
    assert out.get_column(ID).to_list() == load("template").get_column(ID).to_list(), "ids differ from the template"
    path.parent.mkdir(parents=True, exist_ok=True)
    out.write_csv(path)
    print(f"submission: {path}")
