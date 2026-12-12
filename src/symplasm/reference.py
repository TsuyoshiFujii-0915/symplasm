from pathlib import Path

import torch
from torch import Tensor, nn
from transformers import LlamaForCausalLM

from symplasm.artifacts import SOURCE, check_files


class Reference:
    def __init__(self, source: Path) -> None:
        check_files(source, SOURCE)
        self.model, info = LlamaForCausalLM.from_pretrained(
            source,
            local_files_only=True,
            dtype=torch.float32,
            attn_implementation="eager",
            output_loading_info=True,
        )
        if any(info.values()):
            raise ValueError(f"Incomplete reference weights: {info}")
        self.model.eval()

    @torch.inference_mode()
    def forward(self, ids: list[int]) -> dict[str, Tensor]:
        result: dict[str, Tensor] = {}

        def capture_a(
            module: nn.Module, args: tuple[Tensor, ...], output: Tensor
        ) -> None:
            result["a"] = output[0]

        def capture_b(
            module: nn.Module, args: tuple[Tensor, ...], output: Tensor
        ) -> None:
            result["b"] = output[0]

        layers = self.model.model.layers
        with (
            layers[14].register_forward_hook(capture_a),
            layers[29].register_forward_hook(capture_b),
        ):
            result["logits"] = self.model(torch.tensor([ids]), use_cache=False).logits[
                0
            ]
        return result
