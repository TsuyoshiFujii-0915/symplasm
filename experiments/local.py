"""Run two fresh local workers, compare outputs and inject decode failures."""

import argparse
import hashlib
import json
import socket
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import torch

from symplasm.engine import Client
from symplasm.evaluation import evaluate, inputs
from symplasm.rpc import Route, connect


@contextmanager
def launch(
    modules: Path, role: str, device: str
) -> Iterator[tuple[subprocess.Popen[str], int]]:
    command = [
        str(Path(sys.executable).with_name("smp")),
        "worker",
        "serve",
        str(modules / role),
        "--role",
        role,
        "--device",
        device,
        "--port",
        "0",
    ]
    with subprocess.Popen(command, stdout=subprocess.PIPE, text=True) as process:
        try:
            assert process.stdout is not None
            line = process.stdout.readline()
            if not line:
                raise RuntimeError(f"worker {role} did not start")
            ready = json.loads(line)
            if ready["role"] != role or ready["device"] != device:
                raise RuntimeError(f"worker {role} announced wrong route: {ready}")
            yield process, ready["port"]
        finally:
            process.terminate()
            process.wait(timeout=10)


def expect_failure(route: Route, role: str, position: int, token: torch.Tensor) -> str:
    try:
        route.forward(position, token)
    except ConnectionError as error:
        if f"worker {role} failed at position {position}" not in str(error):
            raise
        return str(error)
    raise AssertionError(f"Decode completed despite failure of worker {role}")


def run(modules: Path, reference: Path, device: str, output: Path) -> None:
    output.mkdir(parents=True)
    client = Client(modules / "client")
    prefix, continuation = inputs(client, "english")
    position = len(prefix)
    prompt, token = client.embed(prefix), client.embed(continuation)
    failures = {}
    with launch(modules, "b", device) as (second, b):
        with launch(modules, "a", device) as (first, a):
            status = evaluate(client, (a, b), reference, output / "numerics.json")
            if status != "PASS":
                raise RuntimeError(f"Numerics failed, see {output}")
            with connect(a, b) as route:
                expected = route.forward(0, prompt)
                route.a.sock.shutdown(socket.SHUT_RDWR)
                failures["disconnect"] = expect_failure(route, "a", position, token)
            with connect(a, b) as route:
                actual = route.forward(0, prompt)
                torch.testing.assert_close(actual["b"], expected["b"])
                first.terminate()
                first.wait(timeout=10)
                failures["stop_a"] = expect_failure(route, "a", position, token)
        with launch(modules, "a", device) as (_, a), connect(a, b) as route:
            actual = route.forward(0, prompt)
            torch.testing.assert_close(actual["b"], expected["b"])
            second.terminate()
            second.wait(timeout=10)
            failures["stop_b"] = expect_failure(route, "b", position, token)
    root = Path(__file__).resolve().parents[1]
    sources = [
        Path(__file__).resolve(),
        root / "uv.lock",
        *sorted((root / "src/symplasm").glob("*.py")),
    ]
    receipt = {
        "scope": "single host, shared OS user",
        "sources": {
            str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sources
        },
        "device": device,
        "decode_position": position,
        "expected_errors": failures,
        "status": "PASS",
        "poc": "BLOCKED",
    }
    (output / "faults.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"Local numerics and fault tests: PASS ({output})")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("modules", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", required=True, choices=["cpu", "mps", "cuda"])
    args = parser.parse_args()
    run(args.modules, args.reference, args.device, args.output)


if __name__ == "__main__":
    main()
