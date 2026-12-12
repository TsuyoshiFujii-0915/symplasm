import json
import socket
import subprocess
import unittest
from pathlib import Path

import torch

from symplasm.engine import Client
from symplasm.rpc import connect


class WorkerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client = Client(Path("artifacts/modules/client"))

    def launch(self, role: str) -> tuple[subprocess.Popen[str], int]:
        process = subprocess.Popen(
            [
                "smp",
                "worker",
                "serve",
                f"artifacts/modules/{role}",
                "--role",
                role,
                "--device",
                "cpu",
                "--port",
                "0",
            ],
            stdout=subprocess.PIPE,
            text=True,
        )
        self.addCleanup(self.stop, process)
        assert process.stdout is not None
        ready = json.loads(process.stdout.readline())
        return process, ready["port"]

    @staticmethod
    def stop(process: subprocess.Popen[str]) -> None:
        process.terminate()
        process.wait(timeout=10)
        assert process.stdout is not None
        process.stdout.close()

    def test_role_rejection_disconnect_and_worker_death(self) -> None:
        first, a = self.launch("a")
        second, b = self.launch("b")
        with self.assertRaisesRegex(ValueError, "module"), connect(b, a):
            self.fail("Swapped workers accepted")
        prompt = self.client.embed([3, 4, 5])
        token = self.client.embed([6])
        with connect(a, b) as route:
            expected = route.forward(0, prompt)
            route.a.sock.shutdown(socket.SHUT_RDWR)
            with self.assertRaisesRegex(ConnectionError, "worker a"):
                route.forward(3, token)
        for role, process in [("a", first), ("b", second)]:
            with connect(a, b) as route:
                actual = route.forward(0, prompt)
                torch.testing.assert_close(actual["b"], expected["b"])
                process.terminate()
                process.wait(timeout=10)
                with self.assertRaisesRegex(ConnectionError, f"worker {role}"):
                    route.forward(3, token)
            if role == "a":
                _, a = self.launch("a")
