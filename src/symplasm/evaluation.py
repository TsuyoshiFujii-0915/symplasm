import hashlib
import json
import platform
import time
from importlib.metadata import version
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import Tensor

from symplasm.artifacts import MODEL, MODULES, REVISION
from symplasm.engine import Client
from symplasm.rpc import connect

# Diagnostic gates chosen before S2 evaluation. No fitted LAN tolerances.
GATES = {
    "a_nrmse": 1e-3,
    "b_nrmse": 1e-3,
    "centered_rmse": 1e-3,
    "raw_rmse": 1e-3,
    "kl": 1e-4,
}
CASES = {
    "english": ("Name a season.", " Spring.", 1),
    "unicode": ("雨の日に読む本は？\n📚", "物語を読みましょう。", 16),
    "code": ("Complete the sequence.\nfor i in range(10):", "\n    print(i)", 16),
    "long_decode": ("Count in order.", " 1 2 3 4 5 6 7 8 9 10.", 128),
}


def inputs(client: Client, case: str) -> tuple[list[int], list[int]]:
    prompt, continuation, steps = CASES[case]
    ids = client.tokenizer.encode(continuation, add_special_tokens=False)
    return client.encode(prompt), (ids * steps)[:steps]


def digest(ids: list[int]) -> str:
    return hashlib.sha256(json.dumps(ids).encode()).hexdigest()


def environment() -> dict[str, object]:
    return {
        "model": MODEL,
        "revision": REVISION,
        "modules": MODULES,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": version("transformers"),
        "dtype": "FP32",
        "threads": torch.get_num_threads(),
    }


def build_reference(source: Path, client: Client, dest: Path) -> None:
    from symplasm.reference import Reference

    reference = Reference(source)
    dest.mkdir(parents=True)
    manifest = {}
    for case in CASES:
        prefix, continuation = inputs(client, case)
        ids = prefix + continuation
        path = dest / f"{case}.safetensors"
        values = reference.forward(ids)
        save_file({k: v.contiguous() for k, v in values.items()}, path)
        with path.open("rb") as stream:
            manifest[case] = {
                "input_sha256": digest(ids),
                "prefill": len(prefix),
                "sha256": hashlib.file_digest(stream, "sha256").hexdigest(),
            }
    (dest / "reference.json").write_text(
        json.dumps({"environment": environment(), "cases": manifest}, indent=2) + "\n"
    )


def rms(x: Tensor) -> Tensor:
    return x.square().mean(-1).sqrt()


def compare(
    expected: dict[str, Tensor], observed: dict[str, Tensor]
) -> dict[str, object]:
    metrics = {}
    for key in ("a", "b", "logits"):
        ref, out = expected[key].double(), observed[key].double()
        if (
            ref.shape != out.shape
            or ref.ndim != 2
            or not ref.size(0)
            or not ref.size(1)
        ):
            raise ValueError(f"{key}: invalid shape {ref.shape} vs {out.shape}")
        if not ref.isfinite().all() or not out.isfinite().all():
            raise ValueError(f"{key}: non-finite results")
        delta = out - ref
        metrics[f"{key}_max_abs"] = delta.abs().amax(-1)
        if key != "logits":
            metrics[f"{key}_nrmse"] = rms(delta) / rms(ref).clamp_min(1e-6)
        else:
            metrics["raw_rmse"] = rms(delta)
            metrics["centered_rmse"] = rms(delta - delta.mean(-1, keepdim=True))
            p, q = ref.log_softmax(-1), out.log_softmax(-1)
            metrics["kl"] = (p.exp() * (p - q)).sum(-1)
            top1 = (ref.argmax(-1) == out.argmax(-1)).double().mean().item()
    stats = {
        k: {
            "p99": v.quantile(0.99).item(),
            "max": v.max().item(),
            "worst_index": int(v.argmax()),
        }
        for k, v in metrics.items()
    }
    passed = all(
        stats[k]["p99"] <= gate and stats[k]["max"] <= 5 * gate
        for k, gate in GATES.items()
    )
    return {
        "status": "PASS" if passed else "FAIL",
        "top1_agreement": top1,
        "metrics": stats,
    }


def evaluate(
    client: Client, ports: tuple[int, int], reference: Path, report: Path
) -> str:
    baseline = json.loads((reference / "reference.json").read_text())
    if (
        baseline["environment"]["revision"] != REVISION
        or set(baseline["cases"]) != CASES.keys()
    ):
        raise ValueError("Reference revision or suite mismatch")
    results = {}
    for case in CASES:
        prefix, continuation = inputs(client, case)
        path = reference / f"{case}.safetensors"
        record = baseline["cases"][case]
        with path.open("rb") as stream:
            if record["sha256"] != hashlib.file_digest(stream, "sha256").hexdigest():
                raise ValueError(f"{case}: corrupted reference")
        if record["input_sha256"] != digest(prefix + continuation) or record[
            "prefill"
        ] != len(prefix):
            raise ValueError(f"{case}: input mismatch")
        expected = load_file(path)
        with connect(*ports) as route:
            start = time.perf_counter()
            prefill = route.forward(0, client.embed(prefix))
            prefill["logits"] = client.project(prefill["b"])
            decoding = time.perf_counter()
            rows = []
            for position, token in enumerate(continuation, start=len(prefix)):
                step = route.forward(position, client.embed([token]))
                step["logits"] = client.project(step["b"])
                rows.append(step)
            end = time.perf_counter()
        decode = {key: torch.cat([step[key] for step in rows]) for key in prefill}
        results[case] = {
            "workers": [route.a.device, route.b.device],
            "prefill_tokens": len(prefix),
            "decode_steps": len(rows),
            "prefill_seconds": decoding - start,
            "decode_steps_per_second": len(rows) / (end - decoding),
            "prefill": compare(
                {k: v[: len(prefix)] for k, v in expected.items()}, prefill
            ),
            "decode": compare(
                {k: v[len(prefix) :] for k, v in expected.items()}, decode
            ),
        }
    ok = all(
        r[phase]["status"] == "PASS"
        for r in results.values()
        for phase in ("prefill", "decode")
    )
    status = "PASS" if ok else "FAIL"
    payload = {
        "scope": "B1 vs RPC numerical diagnostic",
        "numerics": status,
        "poc": "BLOCKED",
        "environment": environment(),
        "reference": baseline,
        "p99_limits": GATES,
        "max_factor": 5,
        "results": results,
    }
    report.parent.mkdir(parents=True, exist_ok=True)
    with report.open("x") as out:
        json.dump(payload, out, indent=2, allow_nan=False)
        out.write("\n")
    return status
