import argparse
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hickathon import data, themes
from hickathon.config import DATA_DIR, ID, SOURCE, TEXT
from hickathon.weak import LexiconTeacher

KEEP = [ID, DATE := "date", SOURCE, "log_n_words", "exclamation_present", "question_present",
        "native_interruption_cue", "native_applause_cue", "native_laughter_cue", "nrc_V_mean", "nrc_A_mean",
        "nrc_hit_count_log", "ctx_negation_scope_hit_fraction", "ctx_negation_scope_valence_mean"]


def load_all() -> pl.DataFrame:
    train = data.load("train").with_columns(pl.lit("train").alias("split"))
    test = data.load("test").with_columns(pl.lit("test").alias("split"))
    italy = data.load("italy").with_columns(
        pl.lit("italy").alias(SOURCE), pl.lit(None, dtype=pl.Int64).alias(ID), pl.lit("italy").alias("split"))
    cols = KEEP + [TEXT, "split"]
    return pl.concat([train.select(cols), test.select(cols), italy.select(cols)])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--emotion", choices=["nrc", "model"], default="nrc")
    p.add_argument("--model", type=Path)
    p.add_argument("--oof", type=Path, help="out-of-fold predictions for the training speeches")
    p.add_argument("--targets", type=Path, help="true train targets, kept as valence_true / arousal_true")
    p.add_argument("--blind-oof", type=Path, help="out-of-fold predictions of the transcription-blind model")
    p.add_argument("--output", type=Path, default=DATA_DIR / "corpus.parquet")
    args = p.parse_args()

    df = load_all()
    fr_en = themes.tag_themes(df.filter(pl.col("split") != "italy"))
    it = themes.tag_themes(df.filter(pl.col("split") == "italy"), language="it")
    df = themes.main_theme(pl.concat([fr_en, it]))
    df = data.add_calendar(df)
    lexicon = LexiconTeacher().scores(df)
    df = df.with_columns(pl.Series("valence_lexicon", lexicon[:, 0]), pl.Series("arousal_lexicon", lexicon[:, 1]))

    if args.emotion == "nrc":
        df = df.with_columns(pl.col("nrc_V_mean").alias("valence"), pl.col("nrc_A_mean").alias("arousal"))
    else:
        import joblib

        model = joblib.load(args.model)
        parts = []
        for split in ["train", "test", "italy"]:
            part = df.filter(pl.col("split") == split)
            if split == "train":
                pred = np.load(args.oof)
            else:
                raw = data.load(split)
                if split == "italy":
                    raw = raw.with_columns(pl.lit("italy").alias(SOURCE))
                pred = model.predict(raw)
            parts.append(part.with_columns(pl.Series("valence", pred[:, 0]), pl.Series("arousal", pred[:, 1])))
        df = pl.concat(parts)

    if args.targets or args.blind_oof:
        train_ids = data.load("train").get_column(ID)
        extra = pl.DataFrame({ID: train_ids})
        if args.targets:
            y = data.load_targets(args.targets, train_ids)
            extra = extra.with_columns(pl.Series("valence_true", y[:, 0]), pl.Series("arousal_true", y[:, 1]))
        if args.blind_oof:
            b = np.load(args.blind_oof)
            extra = extra.with_columns(pl.Series("valence_blind", b[:, 0]), pl.Series("arousal_blind", b[:, 1]))
        df = df.join(extra.with_columns(pl.lit("train").alias("split")), on=[ID, "split"], how="left")

    df.drop(TEXT).write_parquet(args.output)
    print(f"{df.height} speeches -> {args.output}")


if __name__ == "__main__":
    main()
