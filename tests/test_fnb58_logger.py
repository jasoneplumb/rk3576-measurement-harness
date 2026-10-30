"""FNB58 bench logger (issue #55): packet decode, CRC, and meta records.

Pure-function tests only — no hidapi, no hardware; the logger imports hid
lazily so these run in the container.
"""
import struct
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'scripts'))

from fnb58_logger import SAMPLES_PER_PACKET, crc8, decode_packet, meta_record


def build_packet(samples, corrupt_crc=False):
    """Build a 64-byte data packet from (v_10uV, a_10uA, dp_mV, dn_mV, t_01C)."""
    body = bytearray([0x04])
    for v, a, dp, dn, t in samples:
        body += struct.pack("<IIHH", v, a, dp, dn)
        body += b"\x00"              # byte 12 of the 15-byte sample: unknown
        body += struct.pack("<H", t)
    body += b"\x00"                  # byte 62: unknown / padding
    assert len(body) == 62
    crc = crc8(bytes(body))
    if corrupt_crc:
        crc ^= 0xFF
    return bytes([0xAA]) + bytes(body) + bytes([crc])


SAMPLES = [
    (510036, 57465, 0, 52, 268),     # 5.10036 V, 0.57465 A, D- 0.052 V, 26.8 C
    (510021, 54459, 0, 52, 268),
    (509966, 51768, 0, 51, 270),
    (509982, 61086, 2800, 2800, 270),  # D+/D- 2.8 V
]


class DecodeTest(unittest.TestCase):
    def test_values_and_derived_power(self):
        samples = decode_packet(build_packet(SAMPLES))
        self.assertEqual(len(samples), SAMPLES_PER_PACKET)
        s = samples[0]
        self.assertEqual(s["v"], 5.10036)
        self.assertEqual(s["a"], 0.57465)
        self.assertAlmostEqual(s["w"], 5.10036 * 0.57465, places=5)
        self.assertEqual(s["dn"], 0.052)
        self.assertEqual(s["temp_c"], 26.8)
        self.assertEqual(samples[3]["dp"], 2.8)
        self.assertTrue(all(x["crc_ok"] for x in samples))

    def test_crc_mismatch_marks_samples_but_still_decodes(self):
        samples = decode_packet(build_packet(SAMPLES, corrupt_crc=True))
        self.assertEqual(len(samples), SAMPLES_PER_PACKET)
        self.assertTrue(all(x["crc_ok"] is False for x in samples))
        self.assertEqual(samples[0]["v"], 5.10036)  # values still decoded

    def test_rejects_non_data_packets(self):
        self.assertIsNone(decode_packet(b"\xaa\x81" + b"\x00" * 62))  # cmd echo
        self.assertIsNone(decode_packet(b"\x00" * 64))                # wrong magic
        self.assertIsNone(decode_packet(build_packet(SAMPLES)[:63]))  # short read

    def test_accepts_list_of_ints(self):
        # hidapi returns list[int], not bytes
        samples = decode_packet(list(build_packet(SAMPLES)))
        self.assertIsNotNone(samples)
        self.assertEqual(samples[0]["v"], 5.10036)


class Crc8Test(unittest.TestCase):
    def test_known_command_checksums(self):
        # The three OpenFNB58 command frames carry their published CRCs.
        for inner, expect in ((b"\x81" + b"\x00" * 61, 0x8E),
                              (b"\x82" + b"\x00" * 61, 0x96),
                              (b"\x83" + b"\x00" * 61, 0x9E)):
            self.assertEqual(crc8(inner), expect)


class MetaTest(unittest.TestCase):
    def test_meta_record_fields(self):
        rec = meta_record("start", serial="X")
        self.assertEqual(rec["type"], "meta")
        self.assertEqual(rec["event"], "start")
        self.assertEqual(rec["serial"], "X")
        self.assertIn("utc", rec)
        self.assertIsInstance(rec["host_ns"], int)


if __name__ == "__main__":
    unittest.main()
