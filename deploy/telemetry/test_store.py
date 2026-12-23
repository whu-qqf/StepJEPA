"""Destructive fault injection confined to newly created scratch archives."""

from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch
from .store import Archive, Session


def emit(s, i):
    return s.rings["event"].emit(dict(seq=i, kind=b"test", detail=b"abc"))


class Storage(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dest = Path(tmp.name) / "run"

    def start(self, **kw):
        return Session(self.dest, {}, 1, ["event"], **kw)

    def complete(self):
        s = self.start()
        for i in range(200):
            emit(s, i)
        time.sleep(0.31)
        emit(s, 200)
        s.finish()
        s.offline_wait()
        self.assertTrue(Archive(self.dest).check()["complete"])

    def test_slow_full(self):
        s = self.start(slow=0.5, capacity=dict(event=2))
        self.assertEqual([emit(s, i) for i in range(3)], [1, 2, 0])
        s.finish()
        self.assertIsNone(s.proc.poll())
        s.offline_wait()
        a = Archive(self.dest)
        self.assertFalse(a.check()["complete"])
        self.assertEqual(a.end["stats"]["event"]["dropped"], 1)
        self.assertEqual(len(list(a.rows("event"))), 2)

    def test_space(self):
        with patch("shutil.disk_usage") as space:
            space.return_value.free = 1
            with self.assertRaises(OSError):
                self.start()
        self.assertFalse(self.dest.exists())

    def test_truncated(self):
        self.complete()
        p = sorted(self.dest.glob("*.z"))[-1]
        p.write_bytes(p.read_bytes()[:-4])
        a = Archive(self.dest)
        self.assertFalse(a.check()["complete"])
        self.assertIn("checksum", str(a.issues))
        self.assertEqual(next(a.rows("event"))["id"], 1)

    def test_corrupt(self):
        self.complete()
        p = sorted(self.dest.glob("*.z"))[0]
        p.write_bytes(b"bad")
        a = Archive(self.dest)
        self.assertFalse(a.check()["complete"])
        self.assertIn("gap", str(a.issues))
        self.assertEqual(list(a.rows("event"))[-1]["id"], 201)

    def test_dead_writer(self):
        s = self.start()
        emit(s, 1)
        deadline = time.monotonic() + 4
        while not list(self.dest.glob("event-*.json")) and time.monotonic() < deadline:
            time.sleep(0.01)
        s.proc.kill()
        s.proc.wait()
        emit(s, 2)
        s.finish()
        with self.assertRaises(RuntimeError):
            s.offline_wait()
        a = Archive(self.dest)
        self.assertFalse(a.check()["complete"])
        self.assertIn("unknown tail", str(a.issues))
        self.assertEqual(len(list(a.rows("event"))), 1)

    def test_reject_and_abort(self):
        s = self.start()
        s.rings["event"].emit(dict(seq=1, kind=b"bad", detail=b"x" * 1025))
        emit(s, 2)
        s.finish(False)
        s.offline_wait()
        a = Archive(self.dest)
        self.assertFalse(a.check()["complete"])
        self.assertEqual(a.end["stats"]["event"]["rejected"], 1)

    def test_gap(self):
        self.complete()
        p = sorted(self.dest.glob("event-*.json"))[0]
        p.unlink()
        self.assertFalse(Archive(self.dest).check()["complete"])
