import json
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hickathon.analysis import adjusted_effects
from hickathon.config import DATA_DIR, ROOT

MEASURES = {"true": "{e}_true", "lexicon": "{e}_lexicon", "model": "{e}", "transcription_blind": "{e}_blind"}


def main() -> None:
    df = pl.read_parquet(DATA_DIR / "corpus.parquet").filter(pl.col("split") == "train").drop_nulls("year")
    df = df.with_columns((pl.col("year") // 5 * 5).cast(pl.String).alias("period"),
                         pl.col("log_n_words").round(0).cast(pl.String).alias("length_bin"))
    out = {}
    for e in ["valence", "arousal"]:
        rows = []
        for name, col in MEASURES.items():
            col = col.format(e=e)
            if col not in df.columns:
                continue
            eff = adjusted_effects(df, col, "source", ["main_theme", "period", "length_bin"], [], reference="uk_commons")
            rows += [{"measure": name, **r} for r in eff.to_dicts()]
        out[e] = rows
        print(e)
        print(pl.DataFrame(rows).select("measure", "source", "raw_effect", "adjusted_effect").pivot(
            on="measure", index="source", values="adjusted_effect"))
    (ROOT / "docs" / "data" / "robustness.json").write_text(json.dumps(out, separators=(",", ":")))


if __name__ == "__main__":
    main()
