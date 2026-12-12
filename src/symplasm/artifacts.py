import hashlib
import json
import shutil
import tempfile
import urllib.request
from pathlib import Path

from safetensors.torch import load_file, save_file

MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
REVISION = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
WEIGHTS = "model.safetensors"
AUX = {
    "config.json": "8eb740e8bbe4cff95ea7b4588d17a2432deb16e8075bc5828ff7ba9be94d982a",
    "tokenizer.json": "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c",
    "tokenizer_config.json": "4ec77d44f62efeb38d7e044a1db318f6a939438425312dfa333b8382dbad98df",
}
SOURCE = {
    **AUX,
    WEIGHTS: "5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c",
}
MODULES = {
    "client": "a780e805f4b5039ed4fa63f3ffef1adba68f7d6daf1ebba5698bd01991815e1d",
    "a": "f0b95ddbd74737c598f354f69c06c21fac3e31523fbd6f5247950922e34e69f0",
    "b": "ade7885e21ca758dfb64d6a3ec23ba826c7467484a2ff281ea9aa8cb935e2a9c",
}
BLOCKS = {"a": range(15), "b": range(15, 30)}


def check_files(directory: Path, expected: dict[str, str]) -> None:
    for name, digest in expected.items():
        path = directory / name
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != actual:
            raise ValueError(
                f"SHA256 mismatch for {path}: expected {digest}, got {actual}"
            )
    extras = {p.name for p in directory.iterdir()} - expected.keys()
    if extras:
        raise ValueError(f"Unexpected files in {directory}: {sorted(extras)}")


def prepare(destination: Path) -> None:
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        for name in SOURCE:
            url = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}"
            with (
                urllib.request.urlopen(url, timeout=90) as response,
                (Path(tmp) / name).open("xb") as out,
            ):
                shutil.copyfileobj(response, out)
        check_files(Path(tmp), SOURCE)
        Path(tmp).rename(destination)


def verify_role(directory: Path, role: str) -> None:
    expected = {WEIGHTS: MODULES[role]}
    if role == "client":
        expected.update(AUX)
    check_files(directory, expected)


def inventory(root: Path) -> dict[str, object]:
    entries = {}
    for role, digest in MODULES.items():
        verify_role(root / role, role)
        weights = load_file(root / role / WEIGHTS)
        entries[role] = {
            "sha256": digest,
            "tensors": {k: list(v.shape) for k, v in weights.items()},
        }
    return {
        "model": MODEL,
        "revision": REVISION,
        "source": SOURCE,
        "storage": "BF16",
        "modules": entries,
    }


def verify(root: Path) -> None:
    if inventory(root) != json.loads((root / "manifest.json").read_text()):
        raise ValueError(f"Manifest mismatch in {root}")


def export(source: Path, destination: Path) -> None:
    check_files(source, SOURCE)
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    full = load_file(source / WEIGHTS)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        root = Path(tmp)
        for role in MODULES:
            directory = root / role
            directory.mkdir()
            if role == "client":
                keys = ["model.embed_tokens.weight", "model.norm.weight"]
                for name in AUX:
                    shutil.copyfile(source / name, directory / name)
            else:
                prefixes = tuple(f"model.layers.{i}." for i in BLOCKS[role])
                keys = [k for k in full if k.startswith(prefixes)]
            save_file({k: full.pop(k) for k in keys}, directory / WEIGHTS)
        if full:
            raise ValueError(f"Unassigned tensors: {sorted(full)}")
        (root / "manifest.json").write_text(
            json.dumps(inventory(root), indent=2) + "\n"
        )
        root.rename(destination)
