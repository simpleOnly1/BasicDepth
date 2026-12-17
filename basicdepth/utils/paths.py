from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
RUNS = PROJECT / "runs"
TRAIN = RUNS / "train"
TEST = RUNS / "test"
