import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("HICKATHON_DATA", ROOT / "data"))
ARTIFACTS_DIR = Path(os.environ.get("HICKATHON_ARTIFACTS", ROOT / "artifacts"))
SUBMISSIONS_DIR = ROOT / "submissions"

ID = "id"
TEXT = "clean_text"
DATE = "date"
SOURCE = "source"
META_COLS = [ID, TEXT, DATE, SOURCE]

TARGETS = ["valence_chunks_weighted_mean", "arousal_chunks_weighted_mean"]

RAW_FILES = {
    "train": "x_train_final.csv",
    "test": "x_test_final.csv",
    "italy": "x_Italia.csv",
    "template": "y_test_zero.csv",
}
