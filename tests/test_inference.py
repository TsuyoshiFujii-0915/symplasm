import unittest
from pathlib import Path

import torch

from symplasm.engine import Client, Stage
from symplasm.reference import Reference


class InferenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        torch.set_num_threads(4)
        cls.reference = Reference(Path("artifacts/source"))
        root = Path("artifacts/modules")
        cls.client = Client(root / "client")
        cls.a = Stage(root / "a", "a", "cpu")
        cls.b = Stage(root / "b", "b", "cpu")

    def test_two_independent_sessions_against_full_prefix(self) -> None:
        for prompt in ["What is one plus one?", "猫と犬\n🐈"]:
            ids = self.client.encode(prompt)
            tokens = ids + [10, 20, 30]
            expected = self.reference.forward(tokens)
            a = self.a.session()
            b = self.b.session()
            position = 0
            for chunk in (ids, [10], [20], [30]):
                middle = a.forward(position, self.client.embed(chunk))
                last = b.forward(position, middle)
                logits = self.client.project(last)
                for name, value in {"a": middle, "b": last, "logits": logits}.items():
                    torch.testing.assert_close(
                        value,
                        expected[name][position : position + len(chunk)],
                        atol=0.001,
                        rtol=0.0001,
                    )
                position += len(chunk)

    def test_invalid_position_and_shape(self) -> None:
        a = self.a.session()
        inputs = self.client.embed([2])
        with self.assertRaisesRegex(ValueError, "position"):
            a.forward(1, inputs)
        with self.assertRaisesRegex(ValueError, "shape"):
            a.forward(0, inputs[:, :-1])
        a.forward(0, inputs)
        with self.assertRaisesRegex(ValueError, "position"):
            a.forward(0, inputs)
