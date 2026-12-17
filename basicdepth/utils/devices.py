"""Single-node execution. Device IDs are relative to CUDA_VISIBLE_DEVICES."""

import os
import socket
import sys

import torch


def configure_devices(spec, module):
    rank = int(os.environ.get("LOCAL_RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    if world != int(os.environ.get("LOCAL_WORLD_SIZE", world)):
        raise ValueError("Use a single node with a shared run directory")
    available = torch.cuda.device_count()
    spec = ",".join(map(str, spec)) if isinstance(spec, list) else str(spec)
    if spec == "cpu" or (spec == "auto" and not available):
        if available:
            # Some upstream image transforms select CUDA independently.
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
            os.execv(sys.executable, [sys.executable, "-m", module, *sys.argv[1:]])
        return "cpu", world, rank, world
    if spec in ("all", "auto"):
        ids = list(range(available if spec == "all" else world))
    else:
        ids = [int(i) for i in spec.split(",")]
    if (
        not ids
        or len(set(ids)) != len(ids)
        or any(i < 0 or i >= available for i in ids)
    ):
        raise ValueError(f"Invalid GPU selection {spec}, {available} visible GPUs")
    if len(ids) > 1 and "LOCAL_RANK" not in os.environ:
        # Static rendezvous avoids a second TCPStore on the same port in torch 2.4.
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        os.execv(
            sys.executable,
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                f"--master-port={port}",
                f"--nproc-per-node={len(ids)}",
                "-m",
                module,
                *sys.argv[1:],
            ],
        )
    if world != len(ids):
        raise ValueError("torchrun process count must match the selected GPU count")
    torch.cuda.set_device(ids[rank])
    return "gpu", ids, rank, world
