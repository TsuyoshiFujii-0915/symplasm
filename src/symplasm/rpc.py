import json
import socket
import struct
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import torch
from torch import Tensor

from symplasm.artifacts import MODULES
from symplasm.engine import LIMIT, WIDTH, Stage

# One TCP connection per session. Version 1 fixes the little-endian FP32 wire layout.
HOST = "127.0.0.1"
TIMEOUT = 30
HELLO = struct.Struct("!4s32s4s")
FRAME = struct.Struct("!III")
VERSION = b"SMP1"


def read_exact(sock: socket.socket, length: int) -> bytearray:
    payload = bytearray(length)
    view = memoryview(payload)
    while view:
        count = sock.recv_into(view)
        if not count:
            raise ConnectionError(f"Connection closed with {len(view)} bytes pending")
        view = view[count:]
    return payload


def send_tensor(sock: socket.socket, position: int, value: Tensor) -> None:
    if value.ndim != 2 or value.size(1) != WIDTH or value.dtype != torch.float32:
        raise ValueError(f"Invalid tensor shape or dtype: {value.shape} {value.dtype}")
    data = value.numpy().astype("<f4", copy=False).tobytes()
    sock.sendall(FRAME.pack(position, value.size(0), len(data)) + data)


def receive_tensor(sock: socket.socket, position: int) -> Tensor:
    pos, count, length = FRAME.unpack(read_exact(sock, FRAME.size))
    if (
        pos != position
        or not 1 <= count <= LIMIT - position
        or (position and count != 1)
    ):
        raise ValueError(
            f"Unexpected position or count ({pos}, {count}), expected position {position}"
        )
    if length != count * WIDTH * 4:
        raise ValueError(f"Invalid FP32 frame length {length} for {count} rows")
    if sys.byteorder != "little":
        raise RuntimeError("SMP1 requires a little-endian host")
    value = torch.frombuffer(read_exact(sock, length), dtype=torch.float32).view(
        count, WIDTH
    )
    if not value.isfinite().all():
        raise ValueError("Non-finite boundary values")
    return value


def serve(stage: Stage, port: int) -> None:
    hello = HELLO.pack(
        VERSION, bytes.fromhex(MODULES[stage.role]), stage.device.encode()
    )
    with socket.create_server((HOST, port), backlog=1) as server:
        print(
            json.dumps(
                {
                    "role": stage.role,
                    "port": server.getsockname()[1],
                    "device": stage.device,
                    "sha256": MODULES[stage.role],
                }
            ),
            flush=True,
        )
        while True:
            sock, _ = server.accept()
            with sock:
                sock.settimeout(TIMEOUT)
                try:
                    sock.sendall(hello)
                    session = stage.session()
                    while sock.recv(1, socket.MSG_PEEK):
                        pos = session.position
                        hidden = receive_tensor(sock, pos)
                        send_tensor(sock, pos, session.forward(pos, hidden))
                    del session
                except (OSError, ValueError) as error:
                    print(
                        f"worker {stage.role} aborted session: {error}",
                        file=sys.stderr,
                        flush=True,
                    )


@dataclass
class Remote:
    role: str
    sock: socket.socket
    device: str

    def forward(self, position: int, value: Tensor) -> Tensor:
        try:
            send_tensor(self.sock, position, value)
            result = receive_tensor(self.sock, position)
            if result.shape != value.shape:
                raise ValueError(f"Unexpected response shape {result.shape}")
            return result
        except (OSError, ValueError) as error:
            raise ConnectionError(
                f"worker {self.role} failed at position {position}: {error}"
            ) from error


@contextmanager
def open_worker(role: str, port: int) -> Iterator[Remote]:
    with socket.create_connection((HOST, port), timeout=TIMEOUT) as sock:
        version, digest, device = HELLO.unpack(read_exact(sock, HELLO.size))
        if version != VERSION or digest.hex() != MODULES[role]:
            raise ValueError(f"Protocol or module mismatch for worker {role}")
        backend = device.rstrip(b"\0").decode()
        if backend not in ("cpu", "mps", "cuda"):
            raise ValueError(f"Unexpected backend for worker {role}")
        yield Remote(role, sock, backend)


@dataclass
class Route:
    a: Remote
    b: Remote

    def forward(self, position: int, hidden: Tensor) -> dict[str, Tensor]:
        try:
            middle = self.a.forward(position, hidden)
            return {"a": middle, "b": self.b.forward(position, middle)}
        except ConnectionError:
            self.a.sock.close()
            self.b.sock.close()
            raise


@contextmanager
def connect(a: int, b: int) -> Iterator[Route]:
    with open_worker("a", a) as first, open_worker("b", b) as second:
        yield Route(first, second)
