import numpy as np

from hickathon import data
from hickathon.config import ID, SUBMISSIONS_DIR
from hickathon.weak import INDICATOR_SETS, AffectIndex, LexiconTeacher, fit_combiner, lexicon_hits


def main() -> None:
    train, test = data.load("train"), data.load("test")
    teacher = LexiconTeacher()
    y_train = teacher.scores(train)
    prior = np.broadcast_to(y_train.mean(0), y_train.shape)
    combiner = fit_combiner(y_train, prior, lexicon_hits(train))
    print(f"shrinkage towards the mean: k = {np.round(combiner.k, 1).tolist()}")

    raw = test.select("nrc_V_mean", "nrc_A_mean").to_numpy().astype(np.float32)
    taught = teacher.scores(test)
    shrunk = combiner.combine(taught, np.broadcast_to(y_train.mean(0), taught.shape), lexicon_hits(test))
    preds = {"lexicon_raw": raw, "lexicon_teacher": taught, "lexicon_shrunk": shrunk}
    for name, indicators in INDICATOR_SETS.items():
        preds[name] = AffectIndex(indicators=indicators).fit(train, y_train).scores(test)
        print(f"correlation of {name} with the teacher: "
              f"{[round(float(np.corrcoef(preds[name][:, j], taught[:, j])[0, 1]), 3) for j in range(2)]}")
    for name, pred in preds.items():
        print(f"{name}: mean {np.round(pred.mean(0), 4).tolist()}, std {np.round(pred.std(0), 4).tolist()}")
        data.write_submission(test.get_column(ID), pred, SUBMISSIONS_DIR / f"{name}.csv")


if __name__ == "__main__":
    main()
