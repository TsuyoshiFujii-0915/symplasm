"""Capture a single public prefill on both local MPS workers."""

import argparse
import json
import socket
import subprocess
import sys
from contextlib import ExitStack, chdir
from pathlib import Path

import torch
from safetensors.torch import load_file

from symplasm.artifacts import MODULES
from symplasm.engine import Client, Stage
from symplasm.evaluation import compare, inputs
from symplasm.rpc import HOST, TIMEOUT, connect, run_session


def trace_worker(directory: Path, role: str, output: Path) -> None:
    stage = Stage(directory, role, "mps")
    if not torch.mps.profiler.is_metal_capture_enabled():
        raise RuntimeError("Start with MTL_CAPTURE_ENABLED=1")
    with socket.create_server((HOST, 0)) as server:
        server.settimeout(TIMEOUT)
        print(server.getsockname()[1], flush=True)
        sock, _ = server.accept()
        with sock, chdir(output), torch.mps.profiler.metal_capture(role):
            if not torch.mps.profiler.is_capturing_metal():
                raise RuntimeError(f"Capture inactive for {role}")
            position = run_session(stage, sock)
    print(
        json.dumps(
            {
                "role": role,
                "device": torch.backends.mps.get_name(),
                "sha256": MODULES[role],
                "positions": position,
            }
        )
    )


def capture(modules: Path, reference: Path, output: Path) -> None:
    client = Client(modules / "client")
    ids, _ = inputs(client, "english")
    expected = load_file(reference / "english.safetensors")
    output.mkdir(parents=True)
    with ExitStack() as stack:
        processes = []
        ports = []
        for role in ("a", "b"):
            proc = stack.enter_context(
                subprocess.Popen(
                    [
                        sys.executable,
                        __file__,
                        "worker",
                        str(modules / role),
                        role,
                        str(output),
                    ],
                    stdout=subprocess.PIPE,
                    text=True,
                )
            )
            stack.callback(proc.terminate)
            assert proc.stdout is not None
            line = proc.stdout.readline()
            if not line:
                raise RuntimeError(f"Capture worker {role} did not start")
            ports.append(int(line))
            processes.append(proc)
        with connect(*ports) as route:
            actual = route.forward(0, client.embed(ids))
            actual["logits"] = client.project(actual["b"])
        receipts = []
        for proc in processes:
            stdout, _ = proc.communicate(timeout=90)
            if proc.returncode:
                raise RuntimeError(
                    f"Capture worker {proc.pid} exited with {proc.returncode}"
                )
            receipt = json.loads(stdout)
            trace = output / f"0000-{receipt['role']}.gputrace"
            if (
                receipt["positions"] != len(ids)
                or not trace.is_dir()
                or not any(trace.iterdir())
            ):
                raise RuntimeError(f"Missing or incomplete capture {trace}")
            receipts.append(receipt)
    result = compare({k: v[: len(ids)] for k, v in expected.items()}, actual)
    (output / "capture.json").write_text(
        json.dumps({"workers": receipts, "comparison": result}, indent=2) + "\n"
    )
    if result["status"] != "PASS":
        raise RuntimeError("Metal prefill comparison failed")
    print(f"Captured both prefill stages in {output}")


def main() -> None:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    worker = commands.add_parser("worker")
    worker.add_argument("module", type=Path)
    worker.add_argument("role", choices=["a", "b"])
    worker.add_argument("output", type=Path)
    run = commands.add_parser("run")
    run.add_argument("modules", type=Path)
    run.add_argument("reference", type=Path)
    run.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "worker":
        trace_worker(args.module, args.role, args.output)
    else:
        capture(args.modules, args.reference, args.output)


if __name__ == "__main__":
    main()
