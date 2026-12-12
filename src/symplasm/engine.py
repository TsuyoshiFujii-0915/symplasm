from __future__ import annotations

import os
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch import Tensor

from symplasm.artifacts import BLOCKS, WEIGHTS, verify_role

WIDTH = 576
LIMIT = 2048


def norm(x: Tensor, scale: Tensor) -> Tensor:
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-5) * scale


class Client:
    def __init__(self, directory: Path) -> None:
        from transformers import AutoTokenizer

        verify_role(directory, "client")
        self.tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
        weights = load_file(directory / WEIGHTS)
        self.table = weights["model.embed_tokens.weight"].float()
        self.scale = weights["model.norm.weight"].float()

    def encode(self, prompt: str) -> list[int]:
        messages = [{"role": "user", "content": prompt}]
        tokens = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_dict=True
        )["input_ids"]
        return list(tokens)

    def embed(self, ids: list[int]) -> Tensor:
        return F.embedding(torch.tensor(ids, dtype=torch.long), self.table)

    def project(self, hidden: Tensor) -> Tensor:
        return F.linear(norm(hidden, self.scale), self.table)


def rotate(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    left, right = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-right, left), dim=-1) * sin


class Stage:
    def __init__(self, directory: Path, role: str, device: str) -> None:
        if device not in ("cpu", "mps", "cuda"):
            raise ValueError(f"Unknown backend {device}")
        if device == "mps" and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") not in (
            None,
            "0",
        ):
            raise RuntimeError("Disable PYTORCH_ENABLE_MPS_FALLBACK before launch")
        self.role = role
        self.device = device
        self.blocks = BLOCKS[role]
        verify_role(directory, role)
        self.weights = {
            k: v.to(device=device, dtype=torch.float32)
            for k, v in load_file(directory / WEIGHTS).items()
        }
        # Use the same FP32 position table for all backends.
        freq = 1.0 / (100000 ** (torch.arange(0, 64, 2).float() / 64))
        angles = torch.outer(torch.arange(LIMIT).float(), freq).repeat(1, 2)
        self.cos = angles.cos().to(device)
        self.sin = angles.sin().to(device)

    def session(self) -> Session:
        return Session(self)


class Session:
    def __init__(self, stage: Stage) -> None:
        self.stage = stage
        self.position = 0
        self.cache: dict[int, tuple[Tensor, Tensor]] = {}

    @torch.inference_mode()
    def forward(self, position: int, hidden: Tensor) -> Tensor:
        if position != self.position:
            raise ValueError(f"Expected position {self.position}, got {position}")
        if hidden.ndim != 2 or hidden.size(1) != WIDTH or hidden.dtype != torch.float32:
            raise ValueError(
                f"Invalid boundary shape or dtype: {hidden.shape}, {hidden.dtype}"
            )
        n = hidden.size(0)
        end = position + n
        if not n or end > LIMIT or (position and n != 1):
            raise ValueError(f"Invalid token count {n} at position {position}")
        if not hidden.isfinite().all():
            raise ValueError("Non-finite input")
        stage = self.stage
        x = hidden.to(stage.device)
        cos, sin = stage.cos[position:end], stage.sin[position:end]
        updated = {}
        mask = (
            torch.full((n, n), -torch.inf, device=stage.device).triu(1)
            if n > 1
            else None
        )
        for i in stage.blocks:
            prefix = f"model.layers.{i}."
            weights = stage.weights
            h = norm(x, weights[prefix + "input_layernorm.weight"])
            q = (
                F.linear(h, weights[prefix + "self_attn.q_proj.weight"])
                .view(n, 9, 64)
                .transpose(0, 1)
            )
            k = (
                F.linear(h, weights[prefix + "self_attn.k_proj.weight"])
                .view(n, 3, 64)
                .transpose(0, 1)
            )
            v = (
                F.linear(h, weights[prefix + "self_attn.v_proj.weight"])
                .view(n, 3, 64)
                .transpose(0, 1)
            )
            q, k = rotate(q, cos, sin), rotate(k, cos, sin)
            if position:
                prev_k, prev_v = self.cache[i]
                k = torch.cat((prev_k, k), dim=1)
                v = torch.cat((prev_v, v), dim=1)
            updated[i] = (k, v)
            scores = (q @ k.repeat_interleave(3, dim=0).transpose(1, 2)) / 8
            if mask is not None:
                scores = scores + mask
            attention = scores.softmax(-1) @ v.repeat_interleave(3, dim=0)
            joined = attention.transpose(0, 1).reshape(n, WIDTH)
            x = x + F.linear(joined, weights[prefix + "self_attn.o_proj.weight"])
            h = norm(x, weights[prefix + "post_attention_layernorm.weight"])
            gate = F.silu(F.linear(h, weights[prefix + "mlp.gate_proj.weight"]))
            up = F.linear(h, weights[prefix + "mlp.up_proj.weight"])
            x = x + F.linear(gate * up, weights[prefix + "mlp.down_proj.weight"])
        result = x.cpu().contiguous()
        if not result.isfinite().all():
            raise ValueError(
                f"Non-finite output from {stage.role} at position {position}"
            )
        self.cache = updated
        self.position = end
        return result
