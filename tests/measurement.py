"""Fast offline checks of trace validation, paired comparison and failure retention."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))
from compare import compare
from measure import parse, summarize


class MeasurementTest(unittest.TestCase):
    def setUp(self):
        self.records = [
            dict(trial=0, mode=mode, case=name, ids=[4, 5], limit=2, prompt_tokens=1,
                 threads=4, draft=1, wall_us=50, ttft_us=10, peak_kib=500,
                 consistent=True, eos=False, **({} if mode == "ar" else dict(
                     rounds=1, batches=1, skipped=0, candidates=1, accepted=1, pad=0,
                     rollback=0, lookup_us=1, forward_us=35, verify_us=1)))
            for mode in ("ar", "fixed", "adaptive", "feedback") for name in ("warmup", "new_case")
        ]

    def test_paired(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(compare(self.records), 0)
            with self.assertRaises((KeyError, ValueError)):
                compare(self.records[:-1])
            with self.assertRaises(ValueError):
                compare(self.records + self.records[:1])

    def test_failure_in_warmup(self):
        self.records[2]["ids"] = [4]
        with tempfile.TemporaryDirectory() as td, contextlib.redirect_stdout(io.StringIO()):
            out = Path(td)
            self.assertEqual(summarize(self.records, out), 1)
            self.assertEqual(compare(self.records), 2)
            result = json.loads((out / "comparison.json").read_text())
            self.assertFalse(result["all_exact"])
            self.assertEqual(result["failures"][0]["index"], 1)
            self.assertEqual(result["trials"][0]["fixed"]["wall_us"], 50)
            self.assertEqual(len((out / "raw.jsonl").read_text().splitlines()), 8)

    def test_reject_inconsistent_counters(self):
        record = dict(self.records[0], mode="fixed")
        line = "RESULT " + json.dumps(record)
        trace = "LA_TRACE 1 1 0 1 1 0 0 1 35 1\n"
        self.assertEqual(parse(trace + line, "fixed", ["warmup"])[0]["accepted"], 1)
        for prefix in ("", trace + trace, "LA_TRACE 1 1 0 1 1 0 1 1 35 1\n"):
            with self.assertRaises(ValueError):
                parse(prefix + line, "fixed", ["warmup"])


if __name__ == "__main__":
    unittest.main()
