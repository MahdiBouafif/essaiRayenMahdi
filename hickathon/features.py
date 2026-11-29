import numpy as np
import polars as pl

from .config import SOURCE, TEXT
from .data import add_calendar, feature_columns
from .themes import load_dictionary, tag_themes

SOURCES = ["assemblee", "senat", "uk_commons", "us_congress"]

_TRANSCRIPTION_KEYS = ("question", "exclamation", "ellipsis", "period_density", "comma_density", "semicolon_density",
                       "colon_density", "dash_density", "quotation", "parenthesis", "repeated_punctuation",
                       "interruption", "applause", "laughter", "punctuation", "bracket", "quote_character",
                       "end_question", "end_exclamation")
TRANSCRIPTION_TEXT_PATTERN = r"[!?…;:«»\"()\[\]]|\.{2,}"


def transcription_columns(columns: list[str]) -> list[str]:
    return [c for c in columns if any(k in c for k in _TRANSCRIPTION_KEYS)]


def add_engineered(df: pl.DataFrame) -> pl.DataFrame:
    df = add_calendar(df)
    df = tag_themes(df) if SOURCE in df.columns else tag_themes(df, language="it")
    src = pl.col(SOURCE) if SOURCE in df.columns else pl.lit("italy")
    return df.with_columns(
        *[(src == s).cast(pl.Int8).alias(f"is_{s}") for s in SOURCES],
        src.is_in(["assemblee", "senat"]).cast(pl.Int8).alias("is_french"),
        pl.col(TEXT).str.len_chars().alias("n_chars_raw"),
        pl.col(TEXT).str.count_matches(r"!").alias("n_exclamations"),
        pl.col(TEXT).str.count_matches(r"\?").alias("n_questions"),
    )


def tabular_columns(df: pl.DataFrame, transcription_blind: bool = False, lexicon_blind: bool = False) -> list[str]:
    from .weak import lexicon_columns

    engineered = ["year", "month", "year_frac", "is_french", "n_chars_raw", "n_exclamations", "n_questions"]
    engineered += [f"is_{s}" for s in SOURCES] + list(load_dictionary())
    base = [c for c in feature_columns(df) if c not in engineered]
    columns = base + engineered
    drop = set()
    if transcription_blind:
        drop |= set(transcription_columns(columns))
    if lexicon_blind:
        drop |= set(lexicon_columns(columns))
    return [c for c in columns if c not in drop]


def blind_text(texts: list[str]) -> list[str]:
    import re

    pattern = re.compile(TRANSCRIPTION_TEXT_PATTERN)
    return [pattern.sub(" ", t) for t in texts]


def to_matrix(df: pl.DataFrame, columns: list[str]) -> np.ndarray:
    return df.select(pl.col(c).cast(pl.Float32) for c in columns).to_numpy()
