import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hickathon.analysis import PARLIAMENT_LABELS, adjusted_effects, mean_ci
from hickathon.config import DATA_DIR, ROOT
from hickathon.themes import theme_labels

EMOTIONS = ["valence", "arousal"]
MIN_WORDS_LOG = float(np.log1p(5))


def to_records(df: pl.DataFrame) -> list[dict]:
    return [{k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items()} for row in df.to_dicts()]


def trends(df: pl.DataFrame) -> dict:
    out = {}
    for e in EMOTIONS:
        t = mean_ci(df.drop_nulls("year"), ["source", "year"], e).filter(pl.col("n") >= 200)
        out[e] = to_records(t)
    return out


def parliaments(df: pl.DataFrame) -> dict:
    sub = df.drop_nulls("year").with_columns(
        (pl.col("year") // 5 * 5).cast(pl.String).alias("period"),
        pl.col("log_n_words").round(0).cast(pl.String).alias("length_bin"),
    )
    out = {"summary": {}, "effects": {}}
    for e in EMOTIONS:
        out["summary"][e] = to_records(mean_ci(sub, ["source"], e))
        eff = adjusted_effects(sub, e, "source", ["main_theme", "period", "length_bin"], [], reference="uk_commons")
        out["effects"][e] = to_records(eff)
    out["transcription"] = to_records(
        sub.group_by("source").agg(
            pl.col("exclamation_present").mean().alias("exclamation_share"),
            pl.col("question_present").mean().alias("question_share"),
            (pl.col("native_interruption_cue") > 0).mean().alias("interruption_share"),
            (pl.col("native_applause_cue") > 0).mean().alias("applause_share"),
            (pl.col("native_laughter_cue") > 0).mean().alias("laughter_share"),
        ).sort("source")
    )
    return out


def themes_by_parliament(df: pl.DataFrame) -> dict:
    sub = df.filter(pl.col("main_theme") != "none")
    base = sub.group_by("source").agg([pl.col(e).mean().alias(f"{e}_base") for e in EMOTIONS])
    agg = sub.group_by("source", "main_theme").agg([pl.col(e).mean() for e in EMOTIONS] + [pl.len().alias("n")])
    agg = agg.join(base, on="source").with_columns([(pl.col(e) - pl.col(f"{e}_base")).alias(f"{e}_rel") for e in EMOTIONS])
    share = df.group_by("source").agg(pl.len().alias("total"))
    agg = agg.join(share, on="source").with_columns((pl.col("n") / pl.col("total")).alias("share"))
    return to_records(agg.drop("total").sort("source", "main_theme"))


def rising_themes(df: pl.DataFrame) -> dict:
    d = df.drop_nulls("year").filter(pl.col("main_theme") != "none")
    for e in EMOTIONS:
        d = d.with_columns((pl.col(e) - pl.col(e).mean().over("source", "year")).alias(f"{e}_resid"))
    rows = []
    for (src, th), g in d.group_by("source", "main_theme"):
        if g.height < 500 or g["year"].n_unique() < 6:
            continue
        x = (g["year_frac"].to_numpy() - 2000.0) / 10.0
        rec = {"source": src, "main_theme": th, "n": g.height}
        for e in EMOTIONS:
            y = g[f"{e}_resid"].to_numpy()
            X = np.column_stack([np.ones_like(x), x])
            beta, *_ = np.linalg.lstsq(X, y, rcond=None)
            resid = y - X @ beta
            se = np.sqrt(np.sum(resid**2) / (len(y) - 2) / np.sum((x - x.mean()) ** 2))
            rec[f"{e}_slope_per_decade"] = float(beta[1])
            rec[f"{e}_slope_se"] = float(se)
        rows.append(rec)
    return to_records(pl.DataFrame(rows).sort("source", "main_theme"))


def themes_by_year(df: pl.DataFrame) -> dict:
    d = df.drop_nulls("year").filter(pl.col("main_theme") != "none")
    for e in EMOTIONS:
        d = d.with_columns((pl.col(e) - pl.col(e).mean().over("source", "year")).alias(f"{e}_rel"))
    agg = d.group_by("source", "main_theme", "year").agg([pl.col(f"{e}_rel").mean() for e in EMOTIONS] + [pl.len().alias("n")])
    return to_records(agg.filter(pl.col("n") >= 30).sort("source", "main_theme", "year"))


def theatre(df: pl.DataFrame) -> dict:
    rows = []
    for src, g in df.group_by("source"):
        g = g.with_columns((pl.col("arousal").rank("ordinal") * 10 / pl.len()).floor().clip(0, 9).alias("decile"))
        t = g.group_by("decile").agg(
            pl.col("arousal").mean().alias("arousal"),
            pl.col("exclamation_present").mean().alias("exclamation_share"),
            (pl.col("native_interruption_cue") > 0).mean().alias("interruption_share"),
            (pl.col("native_applause_cue") > 0).mean().alias("applause_share"),
            pl.len().alias("n"),
        ).with_columns(pl.lit(src[0]).alias("source"))
        rows.append(t)
    return to_records(pl.concat(rows).sort("source", "decile"))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--corpus", type=Path, default=DATA_DIR / "corpus.parquet")
    p.add_argument("--out", type=Path, default=ROOT / "docs" / "data")
    args = p.parse_args()
    df = pl.read_parquet(args.corpus).filter(pl.col("log_n_words") >= MIN_WORDS_LOG)
    args.out.mkdir(parents=True, exist_ok=True)
    results = {
        "meta": {"parliaments": PARLIAMENT_LABELS, "themes": theme_labels(), "n_speeches": df.height},
        "trends": trends(df),
        "parliaments": parliaments(df),
        "themes": themes_by_parliament(df),
        "rising": rising_themes(df),
        "theme_years": themes_by_year(df),
        "theatre": theatre(df),
    }
    for k, v in results.items():
        (args.out / f"{k}.json").write_text(json.dumps(v, ensure_ascii=False, separators=(",", ":")))
    print(f"{df.height} speeches aggregated -> {args.out}")


if __name__ == "__main__":
    main()
