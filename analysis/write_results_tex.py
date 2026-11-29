import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hickathon.config import ARTIFACTS_DIR, ROOT

DATA = ROOT / "docs" / "data"
SRC = {"assemblee": "Asm", "senat": "Sen", "uk_commons": "Uk", "us_congress": "Us", "italy": "It"}
EMO = {"valence": "Val", "arousal": "Aro"}


def fmt(x: float, digits: int = 3) -> str:
    return f"{x:.{digits}f}"


def teacher_weight_by_source(combiner: dict) -> dict[str, list[float]]:
    if "teacher_weight_by_source" in combiner:
        return combiner["teacher_weight_by_source"]
    import numpy as np

    from hickathon import data
    from hickathon.config import SOURCE
    from hickathon.weak import ShrinkageCombiner, lexicon_hits

    train = data.load("train")
    weights = ShrinkageCombiner(k=np.array(combiner["k"])).weights(lexicon_hits(train))
    sources = train.get_column(SOURCE).to_numpy()
    return {s: weights[sources == s].mean(0).tolist() for s in np.unique(sources)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="final")
    p.add_argument("--blind", default="blind")
    p.add_argument("--draft", action="store_true", help="ignore the run artifacts and mark the documents as drafts")
    args = p.parse_args()
    m = {}

    run_path = ARTIFACTS_DIR / f"{args.name}_cv.json"
    draft = args.draft or not run_path.exists()
    run = None if draft else json.loads(run_path.read_text())
    if run is not None and "cv" not in run:
        run = {"cv": run, "cv_by_source": {}, "training_cost": {"wall_minutes": 0, "gpu_kwh": 0, "cpu_core_hours": 0},
               "n_train": 0}
    if run is not None:
        cv = run["cv"]
        for e, k in EMO.items():
            m[f"cv{k}Rmse"] = fmt(cv[f"{e}_rmse"], 4)
            m[f"cv{k}R"] = fmt(cv[f"{e}_pearson"])
            m[f"cv{k}Rsq"] = fmt(cv[f"{e}_r2"])
            for stage, scores in run.get("stages", {}).items():
                m[f"stage{stage.capitalize()}{k}R"] = fmt(scores[f"{e}_pearson"])
            for src, scores in run["cv_by_source"].items():
                m[f"cv{k}Rmse{SRC[src]}"] = fmt(scores[f"{e}_rmse"], 4)
                m[f"cv{k}R{SRC[src]}"] = fmt(scores[f"{e}_pearson"])
        m["cvMeanRmse"] = fmt(cv["mean_rmse"], 4)
        cost = run["training_cost"]
        m["trainMinutes"] = f"{cost['wall_minutes']:.0f}"
        m["trainGpuKwh"] = fmt(cost["gpu_kwh"], 2)
        m["trainCpuHours"] = f"{cost['cpu_core_hours']:.1f}"
        m["nTrain"] = f"{run['n_train']:,}".replace(",", "\\,")

        combiner = run.get("combiner")
        if combiner:
            for j, k in enumerate(EMO.values()):
                m[f"shrinkK{k}"] = f"{combiner['k'][j]:.0f}"
                m[f"teacherWeight{k}"] = f"{100 * combiner['mean_teacher_weight'][j]:.0f}"
                for src, w in teacher_weight_by_source(combiner).items():
                    m[f"teacherWeight{k}{SRC[src]}"] = f"{100 * w[j]:.0f}"
            agree = combiner.get("agreement_with_teacher")
            if agree:
                for e, k in EMO.items():
                    m[f"combinedTeacher{k}R"] = fmt(agree[f"{e}_pearson"])

    board_path = ROOT / "paper" / "leaderboard.json"
    if board_path.exists():
        board = json.loads(board_path.read_text())
        for name, score in board.get("scores", {}).items():
            m["score" + "".join(w.capitalize() for w in name.split("_"))] = fmt(score, 2)
        m["scoreMetric"] = board.get("metric", "score")

    blind_path = ARTIFACTS_DIR / f"{args.blind}_cv.json"
    if not draft and blind_path.exists():
        b = json.loads(blind_path.read_text())["cv"]
        for e, k in EMO.items():
            m[f"blind{k}R"] = fmt(b[f"{e}_pearson"])
            m[f"blind{k}Rmse"] = fmt(b[f"{e}_rmse"], 4)

    par = json.loads((DATA / "parliaments.json").read_text())
    for e, k in EMO.items():
        for r in par["effects"][e]:
            m[f"gap{k}{SRC[r['source']]}Raw"] = fmt(1000 * r["raw_effect"], 1)
            m[f"gap{k}{SRC[r['source']]}Adj"] = fmt(1000 * r["adjusted_effect"], 1)
    for r in par["transcription"]:
        m[f"excl{SRC[r['source']]}"] = fmt(100 * r["exclamation_share"], 1)
    m["nSpeeches"] = "0"
    rob_path = DATA / "robustness.json"
    if not draft and rob_path.exists():
        rob = json.loads(rob_path.read_text())
        for e, k in EMO.items():
            for r in rob[e]:
                tag = {"true": "True", "lexicon": "Lexicon", "model": "Model", "transcription_blind": "Blind"}[r["measure"]]
                m[f"rob{k}{SRC[r['source']]}{tag}"] = fmt(1000 * r["adjusted_effect"], 1)
    meta = json.loads((DATA / "meta.json").read_text())
    m["nSpeeches"] = f"{meta['n_speeches'] / 1e6:.2f}"

    import re

    used = set()
    for tex in (p for p in (ROOT / "paper").glob("*.tex") if p.name != "results.tex"):
        used |= set(re.findall(r"\\((?:cv|gap|excl|rob|blind|train|stage|nTrain|nSpeeches|shrinkK|teacherWeight|"
                               r"combinedTeacher|score)[A-Za-z]*)", tex.read_text()))
    missing = sorted(used - set(m))
    if missing:
        print(f"warning: no value yet for {missing}")
    m.update({k: "\\textbf{??}" for k in missing})
    if run is not None and run["n_train"]:
        tile = {"score": f"r = {cv['valence_pearson']:.2f} / {cv['arousal_pearson']:.2f}",
                "label": "agreement of the text model with the lexicon, out of sample (valence / arousal)",
                "cv": cv, "cv_by_source": run["cv_by_source"], "training_cost": run["training_cost"]}
        (DATA / "model.json").write_text(json.dumps(tile, separators=(",", ":")))

    lines = ["% generated by analysis/write_results_tex.py, do not edit"]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(m.items())]
    if draft:
        lines.append("\\newcommand{\\draftnote}{Draft: emotion figures use the NRC lexicon as a stand-in until the "
                     "trained model is run; ?? marks the numbers that need it.}")
    (ROOT / "paper").mkdir(exist_ok=True)
    (ROOT / "paper" / "results.tex").write_text("\n".join(lines) + "\n")
    print(f"{len(m)} macros -> paper/results.tex")


if __name__ == "__main__":
    main()
