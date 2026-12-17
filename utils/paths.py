"""One output root per activity. Evaluation scripts can also run from evaluation/."""

from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
RUNS = PROJECT / "runs"
TRAIN = RUNS / "train"
TEST = RUNS / "test"
