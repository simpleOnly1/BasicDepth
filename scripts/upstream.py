"""Install a pinned source checkout or launch its original training program."""

import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys
import yaml

project = Path(__file__).resolve().parents[1]
repos = yaml.safe_load((project / "options/upstream.yaml").read_text())
external = Path(os.environ.get("BASICDEPTH_EXTERNAL", project / "external")).resolve()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--install", choices=list(repos))
    group.add_argument("-opt", type=Path)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument(
        "--devices", help="Comma-separated GPU indices for the original trainer"
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("extra", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.install:
        name = args.install
        spec = repos[name]
        dest = external / name
        if dest.exists():
            parser.error(f"Refusing to overwrite {dest}")
        url = f"https://github.com/{spec['repo']}.git"
        cmds = [
            ["git", "init", str(dest)],
            ["git", "-C", str(dest), "fetch", "--depth=1", url, spec["revision"]],
            ["git", "-C", str(dest), "checkout", "--detach", "FETCH_HEAD"],
        ]
        for cmd in cmds:
            print(shlex.join(cmd))
            if not args.dry_run:
                subprocess.run(cmd, check=True)
        return
    recipe = yaml.safe_load(args.opt.read_text()).get("upstream")
    if not recipe:
        parser.error("This option has no upstream training command")
    name = recipe["repo"]
    root = external / name
    extra = args.extra[1:] if args.extra[:1] == ["--"] else args.extra
    argv = recipe["args"]
    if args.devices:
        ids = args.devices.split(",")
        if not all(i.isdecimal() for i in ids) or len(set(map(int, ids))) != len(ids):
            parser.error("Expected distinct numeric GPU IDs")
        n = str(len(ids))
        if name == "RoSAMDepth" and len(ids) > 1:
            parser.error("The original RoSAMDepth trainer accepts one GPU")
        if name in ("RNW", "STEPS"):
            argv[-1] = n
        elif name in ("ACDepth", "md4all"):
            argv.extend(["SYSTEM.DEVICES", n])
        elif name == "DA-W":
            argv = [
                f"--nproc_per_node={n}" if arg.startswith("--nproc_per_node=") else arg
                for arg in argv
            ]
        print("CUDA_VISIBLE_DEVICES=" + args.devices, end=" ")
    cmd = [args.python, *argv, *extra]
    print(root, shlex.join(cmd), flush=True)
    if args.dry_run:
        return
    rev = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=root, text=True
    ).strip()
    if rev != repos[name]["revision"]:
        parser.error(f"Expected {repos[name]['revision']} in {root}")
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join([str(root), os.environ.get("PYTHONPATH", "")]),
    )
    if args.devices:
        env["CUDA_VISIBLE_DEVICES"] = args.devices
    subprocess.run(cmd, cwd=root, env=env, check=True)


if __name__ == "__main__":
    main()
