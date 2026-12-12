import unittest

import torch

from symplasm.evaluation import compare


class EvaluationTest(unittest.TestCase):
    def test_known_boundary_and_state_errors(self) -> None:
        fixture = {
            "a": torch.ones(4, 576),
            "b": torch.ones(4, 576),
            "logits": torch.arange(20, dtype=torch.float32).view(4, 5),
        }
        self.assertEqual(compare(fixture, fixture)["status"], "PASS")
        for name in fixture:
            corrupted = {k: v.clone() for k, v in fixture.items()}
            corrupted[name][-1, 0] += 1
            self.assertEqual(compare(fixture, corrupted)["status"], "FAIL", name)
        swapped = {**fixture, "logits": fixture["logits"].roll(1, 0)}
        self.assertEqual(compare(fixture, swapped)["status"], "FAIL")
        with self.assertRaisesRegex(ValueError, "non-finite"):
            compare(fixture, {**fixture, "b": torch.full((4, 576), float("nan"))})
        with self.assertRaisesRegex(ValueError, "shape"):
            compare(fixture, {**fixture, "a": fixture["a"][:1]})
