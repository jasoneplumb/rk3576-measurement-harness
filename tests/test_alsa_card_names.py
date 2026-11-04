"""Regression guard for issue #81: the harness addresses ALSA cards by card
ID (`rockchipes8388`, `Array`), never by number.

On 2026-11-02 the ROCK 4D enumerated its cards as 0 = Array (reSpeaker),
1 = rockchiphdmi0, 2 = rockchipes8388, so every `hw:1,0` / `amixer -c 1` in the
harness opened the HDMI device. Card numbers follow enumeration order, which
changes per boot; card IDs do not.

This scans the harness's own scripts and capture sources (not the vendored
edge-audio submodule) for a numeric card in any form the harness uses.
Scripts that resolve a number *from the ID* at runtime (`CARD=$(sed ...
/proc/asound/cards)`, then `hw:$CARD,0`) contain no literal number and pass.
"""
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCANNED = [*sorted((ROOT / "scripts").glob("*.sh")),
           *sorted((ROOT / "scripts").glob("*.py")),
           *sorted((ROOT / "capture").glob("*.c")),
           *sorted((ROOT / "capture").glob("*.conf"))]

NUMERIC_CARD = [
    (re.compile(r"\b(?:plug)?hw:\d"), "hw:<number>"),
    (re.compile(r"\bCARD=\d"), "CARD=<number>"),
    (re.compile(r"\bamixer\b[^\n]*\s-c\s+['\"]?\d"), "amixer -c <number>"),
    (re.compile(r"--mixer-cards?\s+['\"]?\d"), "--mixer-card(s) <number>"),
    (re.compile(r"--mixer-cards?['\"],[^\n]*default=\[?['\"]\d"),
     "--mixer-card(s) default <number>"),
]


def numeric_card_refs(text):
    return [(n, why) for n, line in enumerate(text.splitlines(), 1)
            for rx, why in NUMERIC_CARD if rx.search(line)]


class AlsaCardNamesTest(unittest.TestCase):
    def test_patterns_catch_the_forms_81_found(self):
        for bad in ('pcm "hw:1,0"', "CARD=1", "arecord -D hw:1,0",
                    'amixer -q -c 1 cset', "--mixer-cards 1",
                    "p.add_argument('--mixer-card', default='1')",
                    "p.add_argument('--mixer-cards', nargs='*', default=['1', '2'])",
                    "--capture-device plughw:2,0"):
            self.assertTrue(numeric_card_refs(bad), bad)

    def test_patterns_allow_ids_and_runtime_resolution(self):
        for good in ('pcm "hw:CARD=rockchipes8388,DEV=0"', "CARD=rockchipes8388",
                     'arecord -D "hw:CARD=$CARD,DEV=0"', 'amixer -c "$CARD" cget',
                     '--device "hw:$CARD,0" --mixer-card "$CARD"',
                     "p.add_argument('--mixer-card', default='rockchipes8388')",
                     "CARD=$(sed -n 's/^ *\\([0-9]\\{1,\\}\\) \\[rockchipes8388.*/\\1/p' /proc/asound/cards)",
                     "-c 2 -d 2 /dev/null"):     # arecord's channel count, not a card
            self.assertEqual(numeric_card_refs(good), [], good)

    def test_no_numeric_card_in_the_harness(self):
        self.assertTrue(SCANNED)
        found = {str(p.relative_to(ROOT)): refs for p in SCANNED
                 if (refs := numeric_card_refs(p.read_text()))}
        self.assertEqual(found, {}, "address ALSA cards by ID (#81)")

    def test_loopback_views_target_the_codec_by_id(self):
        conf = (ROOT / "capture" / "es8388_loopback.conf").read_text()
        self.assertEqual(conf.count('pcm "hw:CARD=rockchipes8388,DEV=0"'), 2)


if __name__ == "__main__":
    unittest.main()
