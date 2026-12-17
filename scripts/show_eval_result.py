"""Print RNW metrics from one or more completed split directories."""

import argparse
import json
from pathlib import Path
from basicdepth.utils.ui import PyTable


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path)
    args = parser.parse_args()
    keys = ["abs_rel", "sq_rel", "rmse", "rmse_log", "a1", "a2", "a3"]
    table = PyTable(["run", *keys], "RNW evaluation")
    for folder in args.folders:
        values = json.loads((folder / "metrics.json").read_text())
        table.add_item(dict(run=str(folder), **{k: f"{values[k]:.4f}" for k in keys}))
    table.print_table()


if __name__ == "__main__":
    main()
