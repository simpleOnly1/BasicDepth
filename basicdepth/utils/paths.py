from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
TRAIN = PROJECT / "experiments"
TEST = PROJECT / "results"
