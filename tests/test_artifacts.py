import tempfile
import unittest
from pathlib import Path

from safetensors import safe_open

from symplasm.artifacts import export, verify, verify_role


class ArtifactTest(unittest.TestCase):
    def test_partition_and_damage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "modules"
            source = Path("artifacts/source")
            export(source, root)
            verify(root)
            with safe_open(source / "model.safetensors", framework="pt") as original:
                remaining = set(original.keys())
                for role in ("client", "a", "b"):
                    directory = root / role
                    if role != "client":
                        self.assertEqual(
                            {p.name for p in directory.iterdir()}, {"model.safetensors"}
                        )
                    with safe_open(
                        directory / "model.safetensors", framework="pt"
                    ) as part:
                        keys = part.keys()
                        self.assertTrue(keys)
                        for key in keys:
                            remaining.remove(key)
                            if role == "client":
                                self.assertIn(
                                    key,
                                    {"model.embed_tokens.weight", "model.norm.weight"},
                                )
                            else:
                                layer = int(key.split(".")[2])
                                self.assertIn(
                                    layer, range(15) if role == "a" else range(15, 30)
                                )
                            self.assertTrue(
                                original.get_tensor(key).equal(part.get_tensor(key))
                            )
                self.assertFalse(remaining)
            with (root / "a/model.safetensors").open("ab") as stream:
                stream.write(b"damage")
            with self.assertRaisesRegex(ValueError, "SHA256.*a/model"):
                verify(root)
            (root / "b/model.safetensors").unlink()
            with self.assertRaises(FileNotFoundError):
                verify_role(root / "b", "b")
