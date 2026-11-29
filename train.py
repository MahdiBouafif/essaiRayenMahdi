import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import polars as pl

from hickathon import data
from hickathon.config import ARTIFACTS_DIR, ID, SOURCE, SUBMISSIONS_DIR, TEXT
from hickathon.frugality import EnergyMeter
from hickathon.metrics import format_report, report, report_by_group
from hickathon.models import EmotionModel
from hickathon.weak import LexiconTeacher, WeakEmotionModel, fit_combiner, lexicon_hits


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--weak", action="store_true", help="no labels: learn the lexicon teacher (hickathon/weak.py)")
    source.add_argument("--targets", type=Path, help="CSV with id + the two targets for the train set")
    p.add_argument("--name", default="model", help="name of the run (artifact and submission file names)")
    p.add_argument("--n-rows", type=int, default=None, help="train on the first rows only (quick checks)")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--no-text", action="store_true", help="skip the TF-IDF ridge stage")
    p.add_argument("--neural", action="store_true", help="add the from-scratch transformer stage (GPU)")
    p.add_argument("--neural-epochs", type=int, default=4)
    p.add_argument("--pretrain-epochs", type=int, default=0,
                   help="masked-word pre-training of the transformer on all speeches (train, test, Italy), no labels")
    p.add_argument("--transcription-blind", action="store_true",
                   help="ablation: drop punctuation and stage-direction signals from features and text")
    p.add_argument("--no-submission", action="store_true", help="do not predict the test set")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.time()
    train = data.load("train")
    if args.n_rows:
        train = train.sample(args.n_rows, seed=0)
    teacher = LexiconTeacher() if args.weak else None
    y = teacher.scores(train) if args.weak else data.load_targets(args.targets, train.get_column(ID))
    print(f"train: {train.shape}, targets: {y.shape} ({'lexicon teacher' if args.weak else args.targets})", flush=True)

    model = EmotionModel(use_text=not args.no_text, use_neural=args.neural, neural_epochs=args.neural_epochs,
                         transcription_blind=args.transcription_blind, lexicon_blind=args.weak, n_folds=args.folds,
                         pretrain_epochs=args.pretrain_epochs)
    unlabelled = None
    if args.neural and args.pretrain_epochs:
        unlabelled = [t for split in ("test", "italy") for t in data.load(split).get_column(TEXT).to_list()]
    with EnergyMeter() as meter:
        oof = model.fit(train, y, unlabelled_texts=unlabelled)
    by_source = report_by_group(y, oof, train.get_column(SOURCE).to_numpy())
    for src, scores in by_source.items():
        print(f"  {src:12s} {format_report(scores)}")
    print(f"cost of training: {meter.summary()}")

    summary = {"cv": model.cv_scores, "cv_by_source": by_source, "training_cost": meter.summary(),
               "stages": {k: report(y, v) for k, v in model.stage_oof.items() if v is not None},
               "n_train": len(y), "args": {k: str(v) for k, v in vars(args).items()}}
    final = model
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    if args.weak:
        hits = lexicon_hits(train)
        combiner = fit_combiner(y, oof, hits)
        final = WeakEmotionModel(teacher, model, combiner)
        combined = combiner.combine(y, oof, hits)
        np.save(ARTIFACTS_DIR / f"{args.name}_combined_oof.npy", combined)
        weights = combiner.weights(hits)
        sources = train.get_column(SOURCE).to_numpy()
        summary["combiner"] = {"k": combiner.k.tolist(), "noise": combiner.noise,
                               "mean_teacher_weight": weights.mean(0).tolist(),
                               "teacher_weight_by_source": {s: weights[sources == s].mean(0).tolist()
                                                            for s in np.unique(sources)},
                               "agreement_with_teacher": report(y, combined)}
        print(f"combiner: k = {np.round(combiner.k, 1).tolist()}, mean teacher weight "
              f"{np.round(combiner.weights(hits).mean(0), 3).tolist()}", flush=True)
    model.save(ARTIFACTS_DIR / f"{args.name}_student.joblib" if args.weak else ARTIFACTS_DIR / f"{args.name}.joblib")
    if args.weak:
        oof_stages, model.stage_oof = model.stage_oof, {}
        joblib.dump(final, ARTIFACTS_DIR / f"{args.name}.joblib", compress=3)
        model.stage_oof = oof_stages
    np.save(ARTIFACTS_DIR / f"{args.name}_oof.npy", oof)
    for stage, pred in model.stage_oof.items():
        if pred is not None:
            np.save(ARTIFACTS_DIR / f"{args.name}_{stage}_oof.npy", pred)
    (ARTIFACTS_DIR / f"{args.name}_cv.json").write_text(json.dumps(summary, indent=2))

    if not args.no_submission:
        test = data.load("test")
        with EnergyMeter() as meter:
            parts = final.predict_parts(test) if args.weak else {"": model.predict(test)}
        print(f"cost of test inference ({len(test)} rows): {meter.summary()}")
        for part, pred in parts.items():
            name = args.name if part in ("", "combined") else f"{args.name}_{part}"
            data.write_submission(test.get_column(ID), pred, SUBMISSIONS_DIR / f"{name}.csv")
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
