import socket
import struct
import unittest

from symplasm.rpc import receive_tensor


class WireTest(unittest.TestCase):
    def test_invalid_frames_fail_before_payload(self) -> None:
        for position, count, size in [
            (0, 2049, 2049 * 576 * 4),
            (0, 1, 1),
            (1, 1, 576 * 4),
            (0, 0, 0),
        ]:
            left, right = socket.socketpair()
            with left, right, self.assertRaises(ValueError):
                left.sendall(struct.pack("!III", position, count, size))
                left.shutdown(socket.SHUT_WR)
                receive_tensor(right, 0)
