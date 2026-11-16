import importlib.util
from pathlib import Path
import socket
import threading
import unittest

path = Path(__file__).resolve().parents[1] / "terminal_teleop.py"
spec = importlib.util.spec_from_file_location("terminal_teleop", path)
teleop = importlib.util.module_from_spec(spec)
spec.loader.exec_module(teleop)


class KeyboardTests(unittest.TestCase):
    def test_split_arrows_and_application_mode(self):
        keys = teleop.KeyDecoder()
        self.assertEqual(keys.feed(b"\x1b["), [])
        self.assertEqual(keys.feed(b"A\x1b[B\x1bOC\x1b[D"), [1, 2, 4, 3])

    def test_stop_exit_unknown_and_partial_escape(self):
        keys = teleop.KeyDecoder()
        self.assertEqual(keys.feed(b" xq\x03"), [0, 0, -1, -1])
        self.assertEqual(keys.feed(b"\x1b"), [])
        self.assertEqual(keys.feed(b"q"), [0, -1])

    def test_release_and_repeat_do_not_latch_motion(self):
        lease = teleop.KeyLease()
        self.assertEqual(lease.command(0), 0)
        lease.update(1, 1.0)
        self.assertEqual(lease.command(1.5), 1)  # Default key-repeat delay.
        lease.update(1, 1.55)
        self.assertEqual(lease.command(2.19), 1)
        self.assertEqual(lease.command(2.21), 0)
        lease.update(2, 3.0)
        lease.update(0, 3.1)
        self.assertEqual(lease.command(3.1), 0)


class ProtocolTests(unittest.TestCase):
    def test_fragmented_tcl_response(self):
        client, server = socket.socketpair()
        def worker():
            data = b""
            while not data.endswith(b"\x1a"):
                data += server.recv(1024)
            self.assertEqual(data, b"read_memory 0x20000000 32 2\x1a")
            server.sendall(b"0x1 ")
            server.sendall(b"0x2\x1a")
            server.close()
        thread = threading.Thread(target=worker)
        thread.start()
        connection = teleop.TclConnection(client)
        self.assertEqual(connection.execute("read_memory 0x20000000 32 2"), "0x1 0x2")
        client.close()
        thread.join()

    def test_connection_failure_is_bounded(self):
        client, server = socket.socketpair()
        server.close()
        with self.assertRaises((ConnectionError, OSError)):
            teleop.TclConnection(client).execute("read_memory 0x20000000 32 2")
        client.close()

    def test_real_mailbox_publication_order(self):
        # In-memory target is the hardware boundary; real client publishes commands.
        class Target:
            def __init__(self):
                self.words = [teleop.MAGIC, 0xffffff00, 0, 1, 0, 0, 0, 0, 0, 0]
                self.writes = []
            def execute(self, command):
                if command.startswith("read_memory"):
                    return " ".join(hex(x) for x in self.words)
                for part in command.split(";"):
                    _, addr, value = part.split()
                    index = (int(addr, 0) - 0x20000000) // 4
                    self.words[index] = int(value, 0)
                    self.writes.append(index)
                return ""
        target = Target()
        box = teleop.Mailbox(target, 0x20000000)
        box.validate()
        box.send(1)
        self.assertEqual(target.words[1:3], [1, 0])
        self.assertEqual(target.writes, [1])  # Sequence and command in ONE aligned write.
        target.words[0] = 0
        with self.assertRaises(RuntimeError):
            box.validate()
        target.writes.clear()
        with self.assertRaises(RuntimeError):
            box.send(0)
        self.assertEqual(target.writes, [])  # Failed validation must never write SRAM.

    def test_unvalidated_mailbox_cannot_write(self):
        client, server = socket.socketpair()
        box = teleop.Mailbox(teleop.TclConnection(client), 0x20000000)
        try:
            with self.assertRaises(RuntimeError):
                box.send(0)
        finally:
            client.close()
            server.close()

    def test_elf_address_is_not_hardcoded(self):
        self.assertEqual(teleop.mailbox_address(
            "20001234 D g_terminal_mailbox\n20004000 B other\n"), 0x20001234)
        with self.assertRaises(RuntimeError):
            teleop.mailbox_address("20001234 D other\n")


if __name__ == "__main__":
    unittest.main()
