import re
from functools import lru_cache
from pathlib import Path

import openpyxl
import polars as pl

from .config import DATA_DIR, SOURCE, TEXT

THEME_FILE = "dictionnaire_thematiques_parlement.xlsx"
LANGUAGE_OF_SOURCE = {"assemblee": "fr", "senat": "fr", "uk_commons": "en", "us_congress": "en", "italy": "it"}
_COLUMN_OF_LANGUAGE = {"fr": 1, "en": 2, "it": 3}
POLYSEMOUS_WEIGHT = 0.5


def _slug(name: str) -> str:
    return "theme_" + name.split()[0]


@lru_cache
def load_dictionary(path: Path = DATA_DIR / THEME_FILE) -> dict[str, dict]:
    wb = openpyxl.load_workbook(path, read_only=True)
    themes = {}
    for ws in wb.worksheets:
        rows = list(ws.iter_rows(values_only=True))
        terms = {lang: [] for lang in _COLUMN_OF_LANGUAGE}
        for row in rows[3:]:
            if row[0] is None:
                continue
            polysemous = str(row[5] or "").strip().lower() == "oui"
            for lang, col in _COLUMN_OF_LANGUAGE.items():
                if row[col]:
                    terms[lang].append((str(row[col]).strip(), polysemous))
        themes[_slug(ws.title)] = {"label": rows[0][0], "terms": terms}
    return themes


def _is_acronym(term: str) -> bool:
    letters = [c for c in term if c.isalpha()]
    return len(term) <= 6 and len(letters) >= 2 and all(c.isupper() for c in letters)


def _pattern(terms: list[str], case_sensitive: bool) -> str | None:
    if not terms:
        return None
    body = "|".join(re.escape(t) for t in sorted(set(terms), key=len, reverse=True))
    return ("" if case_sensitive else "(?i)") + r"\b(?:" + body + r")\b"


def _theme_expr(terms: list[tuple[str, bool]], text: pl.Expr) -> pl.Expr:
    score = pl.lit(0.0)
    for polysemous in (False, True):
        group = [t for t, p in terms if p == polysemous]
        weight = POLYSEMOUS_WEIGHT if polysemous else 1.0
        for case_sensitive in (True, False):
            pat = _pattern([t for t in group if _is_acronym(t) == case_sensitive], case_sensitive)
            if pat:
                score = score + weight * text.str.count_matches(pat).cast(pl.Float64)
    return score


def tag_themes(df: pl.DataFrame, language: str | None = None) -> pl.DataFrame:
    themes = load_dictionary()
    text = pl.col(TEXT)
    if language is not None:
        return df.with_columns(
            _theme_expr(spec["terms"][language], text).alias(tid) for tid, spec in themes.items()
        )
    lang = pl.col(SOURCE).replace_strict(LANGUAGE_OF_SOURCE, default="en")
    exprs = []
    for tid, spec in themes.items():
        expr = pl.when(lang == "fr").then(_theme_expr(spec["terms"]["fr"], text))
        expr = expr.otherwise(_theme_expr(spec["terms"]["en"], text))
        exprs.append(expr.alias(tid))
    return df.with_columns(exprs)


def theme_labels() -> dict[str, str]:
    return {tid: spec["label"] for tid, spec in load_dictionary().items()}


def main_theme(df: pl.DataFrame, min_score: float = 1.0) -> pl.DataFrame:
    cols = list(load_dictionary())
    best = pl.concat_list(cols).list.arg_max()
    top = pl.max_horizontal(cols)
    names = pl.Series(cols)
    return df.with_columns(
        pl.when(top >= min_score).then(best.map_elements(lambda i: names[i], return_dtype=pl.String))
        .otherwise(pl.lit("none")).alias("main_theme")
    )
