import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hickathon import data
from hickathon.config import ROOT, TARGETS, TEXT
from hickathon.features import add_engineered, to_matrix, transcription_columns
from hickathon.models import EmotionModel

FAMILIES = [
    ("Text model: TF-IDF ridge", lambda c: c.startswith("ridge_")),
    ("Text model: transformer", lambda c: c.startswith("neural_")),
    ("Transcription cues (punctuation, stage directions)", None),
    ("NRC emotion lexicon", lambda c: c.startswith("nrc_")),
    ("Emotional words in context", lambda c: c.startswith("ctx_")),
    ("GloVe word averages", lambda c: c.startswith("glove_")),
    ("Pronouns, modality, framing", lambda c: c.startswith(("native_", "en_"))),
    ("Topic (10 themes)", lambda c: c.startswith("theme_")),
    ("Chamber and date", lambda c: c.startswith("is_") or c in {"year", "month", "year_frac"}),
    ("Length and style", lambda c: True),
]


def family_of(col: str, transcription: set[str]) -> str:
    if col in transcription:
        return FAMILIES[2][0]
    for name, rule in FAMILIES:
        if rule is not None and rule(col):
            return name
    return FAMILIES[-1][0]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, default=ROOT / "artifacts" / "final_student.joblib")
    p.add_argument("--n", type=int, default=20_000)
    args = p.parse_args()

    model = EmotionModel.load(args.model)
    df = add_engineered(data.load("train").sample(args.n, seed=1))
    texts = model._texts(df)
    X_tab = to_matrix(df, model.columns)
    names = list(model.columns)
    stages = []
    if model.use_text:
        stages.append(model.text_stage.predict(texts))
        names += ["ridge_valence", "ridge_arousal"]
    if model.use_neural:
        stages.append(model.neural_stage.predict(texts, X_tab))
        names += ["neural_valence", "neural_arousal"]
    X = np.hstack([X_tab] + stages)
    transcription = set(transcription_columns(names))
    fam = [family_of(c, transcription) for c in names]

    out = {}
    for j, target in enumerate(TARGETS):
        booster = model.boosters[j].get_booster()
        booster.set_param({"device": "cpu"})
        contrib = booster.predict(xgb.DMatrix(X, feature_names=None), pred_contribs=True)[:, :-1]
        per_feature = np.abs(contrib).mean(axis=0)
        table = pl.DataFrame({"feature": names, "family": fam, "mean_abs_shap": per_feature})
        by_family = table.group_by("family").agg(pl.col("mean_abs_shap").sum()).sort("mean_abs_shap", descending=True)
        top = table.sort("mean_abs_shap", descending=True).head(15)
        out[target.split("_")[0]] = {"families": by_family.to_dicts(), "top_features": top.to_dicts()}
        print(target)
        print(by_family)
    (ROOT / "docs" / "data" / "explain.json").write_text(json.dumps(out, separators=(",", ":")))


if __name__ == "__main__":
    main()
