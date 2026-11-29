import numpy as np
import polars as pl
import pytest

from hickathon.config import DATA_DIR
from hickathon.features import blind_text, tabular_columns, transcription_columns
from hickathon.metrics import report, report_by_group

needs_dictionary = pytest.mark.skipif(not (DATA_DIR / "dictionnaire_thematiques_parlement.xlsx").exists(),
                                      reason="theme dictionary not in data/")


def test_report_perfect_prediction():
    y = np.random.default_rng(0).normal(size=(100, 2))
    r = report(y, y)
    assert r["mean_rmse"] == pytest.approx(0.0)
    assert r["valence_pearson"] == pytest.approx(1.0)


def test_report_by_group_splits_rows():
    y = np.arange(12, dtype=float).reshape(6, 2)
    out = report_by_group(y, y + 1.0, ["a", "a", "a", "b", "b", "b"])
    assert set(out) == {"a", "b"}
    assert out["a"]["valence_rmse"] == pytest.approx(1.0)


def test_blind_text_removes_transcription_marks():
    assert "!" not in blind_text(["C'est énorme ! (Applaudissements)"])[0]
    assert blind_text(["Hear, hear."])[0] == "Hear, hear."


def test_transcription_columns_are_dropped():
    cols = ["exclamation_density", "nrc_V_mean", "native_applause_cue", "glove_mean_00"]
    assert set(transcription_columns(cols)) == {"exclamation_density", "native_applause_cue"}


@needs_dictionary
def test_theme_tagging_by_language():
    from hickathon.themes import main_theme, tag_themes

    df = pl.DataFrame({
        "source": ["assemblee", "uk_commons", "senat"],
        "clean_text": ["La réforme des retraites et l'âge légal.", "Asylum seekers crossing the borders.",
                       "La parole est à M. le président."],
    })
    out = main_theme(tag_themes(df))
    assert out["main_theme"].to_list() == ["theme_03", "theme_04", "none"]


@needs_dictionary
def test_theme_acronyms_are_case_sensitive():
    from hickathon.themes import tag_themes

    df = pl.DataFrame({"source": ["uk_commons"] * 2, "clean_text": ["The UN Security Council met.", "un"]})
    out = tag_themes(df)
    assert out["theme_09"][0] > 0 and out["theme_09"][1] == 0


def test_tabular_columns_blind_subset():
    df = pl.DataFrame({"id": [0], "clean_text": ["x"], "date": ["2020-01-01"], "source": ["senat"],
                       "exclamation_density": [1.0], "nrc_V_mean": [0.5], "year": [2020]})
    full, blind = tabular_columns(df), tabular_columns(df, transcription_blind=True)
    assert "exclamation_density" in full and "exclamation_density" not in blind


def test_teacher_reverses_negated_valence():
    from hickathon.weak import LexiconTeacher

    df = pl.DataFrame({"nrc_V_mean": [0.7, 0.7], "nrc_A_mean": [0.5, 0.5],
                       "ctx_negation_scope_hit_fraction": [0.0, 0.5], "ctx_negation_scope_valence_mean": [0.5, 0.9]})
    v = LexiconTeacher(negation_weight=0.5).scores(df)[:, 0]
    assert v[0] == pytest.approx(0.7)
    assert v[1] == pytest.approx(0.7 + 0.5 * 0.5 * (1 - 1.8))


def test_shrinkage_recovers_noise_ratio():
    from hickathon.weak import ShrinkageCombiner

    rng = np.random.default_rng(0)
    n = rng.integers(1, 200, 200_000).astype(float)
    truth = rng.normal(0.5, 0.03, n.size)
    student = truth + rng.normal(0, 0.02, n.size)
    teacher = truth + rng.normal(0, 0.15 / np.sqrt(n))
    comb = ShrinkageCombiner().fit(teacher[:, None], student[:, None], n)
    assert comb.k[0] == pytest.approx(0.15**2 / 0.02**2, rel=0.1)
    pred = comb.combine(teacher[:, None], student[:, None], n)[:, 0]
    assert np.mean((pred - truth) ** 2) < min(np.mean((teacher - truth) ** 2), np.mean((student - truth) ** 2))
