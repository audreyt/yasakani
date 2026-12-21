# SPDX-License-Identifier: Apache-2.0
import struct
import unittest
from unittest import mock

from tests.test_qwen4_qualify import ToyEngine

from yasakani.qwen4_state_diff import compare, differences


def fixture(ple=3):
    # One GDN and one RotG4 layer, four tokens, vocab of two.
    size = 136 + 2195456 + 8 + 2176 + 32768 + 1048576 + 2048 + 132 + 520 + 8 + 760
    b = bytearray(size)
    struct.pack_into("<4sII", b, 0, b"YQ4S", 3, 136)
    struct.pack_into("<Q", b, 16, size)
    struct.pack_into("<11i", b, 32, 1, 1, 2048, 2, 64, 1, ple, 0, 0, 0, 4)
    struct.pack_into("<ii", b, 104, 1, 760)
    return b


class StateDiffTest(unittest.TestCase):
    def test_components(self):
        a = fixture()
        b = a.copy()
        self.assertEqual(differences(a, b), {})
        for offset in (12, 84, 92, 136, 136 + 2097152, 136 + 2195456, -1421, -1289, -769, -768, -1):
            b[offset] = 1
        self.assertEqual(differences(a, b), {
            "header_crc": 1, "ple_host": 1, "payload_crc": 1, "gdn_state.0": 1, "gdn_conv.0": 1,
            "ple_device_mmap": 1, "kv_tags.0": 1, "index.0": 1, "index_tail.0": 1, "logits": 1, "host": 1,
        })

    def test_pinned_device_context(self):
        a = fixture(1)
        b = a.copy()
        b[136 + 2195456] = 1
        self.assertEqual(differences(a, b), {"ple_device": 1})

    def test_incompatible(self):
        a = fixture()
        for offset in (4, 8, 16, 24, 72, 108):
            b = a.copy()
            b[offset] ^= 1
            with self.assertRaises(ValueError):
                differences(a, b)
        with self.assertRaises(ValueError):
            differences(a[:-1], a[:-1])

    def test_restore_and_force_same_token(self):
        engine = ToyEngine()
        buf = mock.Mock()
        engine.host_buffer = mock.Mock(return_value=buf)
        engine.state_bytes = lambda: 1
        engine.save_state = lambda b: (engine.pos, engine.history)

        def restore(b, saved, tokens, prediction):
            self.assertIs(b, buf)
            engine.pos, engine.history = saved

        engine.restore_state = restore
        blob = fixture()
        changed = blob.copy()
        changed[136] = 1
        with mock.patch("yasakani.qwen4_state_diff.snapshot", side_effect=[blob, blob, changed, blob]):
            result = compare(engine, [1, 2, 3, 4, 5], 2, 2)
        self.assertEqual(result["verify"]["bytes_changed"], {"gdn_state.0": 1})
        self.assertTrue(all(x["continuation_exact"] for x in result.values()))
        self.assertIn(("verify", 2, 2, True, False, False), engine.events)
        self.assertIn(("prefill", 2, 4), engine.events)
        buf.free.assert_called_once()

        with mock.patch("yasakani.qwen4_state_diff.snapshot", return_value=blob):
            wide = compare(engine, list(range(13)), 2, 10)
        self.assertIn(("verify", 2, 8, True, False, False), engine.events)
        self.assertIn(("verify", 10, 2, True, False, False), engine.events)
        self.assertIn(("prefill", 2, 12), engine.events)
        self.assertIn(("prefill", 10, 12), engine.events)
        self.assertTrue(wide["prefill_by_8"]["continuation_exact"])

    def test_invalid_span(self):
        for start, width in ((0, 1), (2, 0), (10, 2)):
            with self.assertRaises(ValueError):
                compare(None, list(range(12)), start, width)
