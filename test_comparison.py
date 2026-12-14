"""Offline checks for the follow-up runs. All HTTP responses here are fixtures."""

import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import compare
import eval as pilot
import luna


class ComparisonTests(unittest.TestCase):
    def test_nei_is_assigned_per_cited_document(self):
        claims = [{"id": 1, "claim": "text", "cited_doc_ids": [11, 12, 12],
                   "evidence": {"11": [{"label": "SUPPORT"}]}}]
        pairs = pilot.make_pairs(claims, {11: "a", 12: "b", 13: "unrelated"})
        self.assertEqual([(p.doc_id, p.gold) for p in pairs], [(11, "SUPPORTS"), (12, "NEI")])

    def test_archive_roundtrip(self):
        report, table = compare.compare(pilot.ROOT / "data")
        self.assertEqual(report, compare.read(compare.OUT / "report.json"))
        self.assertEqual(table, (compare.OUT / "pairs.csv").read_text())
        rows = list(csv.DictReader(io.StringIO(table)))
        self.assertEqual(len(rows), 90)
        self.assertEqual(sum(r["jev_route"] == "review" for r in rows), 6)
        self.assertEqual(len(compare.RUNS), 5)
        for name in compare.RUNS:
            score = report["models"][name]
            self.assertEqual(sum(r[name] == r["reference"] for r in rows), score["correct"])
            self.assertEqual(sum(r[name] == "NEI" for r in rows), score["predicted_nei"])
            for label in pilot.LABELS:
                subset = [r for r in rows if r["reference"] == label]
                self.assertEqual(len(subset), 30)
                self.assertEqual(sum(r[name] == label for r in subset), score["correct_by_label"][label])

    def test_missing_and_reordered_rows_are_rejected(self):
        _, _, held = compare.sample(pilot.ROOT / "data")
        path = compare.OUT / "luna-low-held-out.json"
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            compare.validate_rows(path.with_name("missing.json"), held, "luna-low", luna.SETTINGS)
        with self.assertRaisesRegex(ValueError, "manifest"):
            compare.validate_rows(path, held[::-1], "luna-low", luna.SETTINGS)

    def test_luna_uses_only_claim_and_abstract(self):
        pair = pilot.Pair(1, 2, "NEI", "a", "b")
        request = luna.payload(pair)
        self.assertEqual(luna.SETTINGS, compare.read(compare.OUT / "luna-low-settings.json"))
        protocol = compare.read(compare.PILOT / "protocol.json")
        self.assertEqual(request["messages"][0]["content"], protocol["baseline_prompt"])
        self.assertEqual(json.loads(request["messages"][1]["content"]), {"claim": "a", "abstract": "b"})
        self.assertEqual(request["reasoning_effort"], "low")
        self.assertNotIn("temperature", request)

    @patch("builtins.print")
    def test_luna_recovery_billing_and_invalid_reply(self, _progress):
        pairs = [pilot.Pair(1, 11, "SUPPORTS", "a", "b"), pilot.Pair(2, 22, "NEI", "c", "d")]

        def fixture(answer):
            response = {"model": "gpt-6-luna",
                        "choices": [{"message": {"content": answer}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 200, "completion_tokens": 30,
                                  "prompt_tokens_details": {"cached_tokens": 100},
                                  "completion_tokens_details": {"reasoning_tokens": 25}}}
            return io.BytesIO(json.dumps(response).encode())

        with tempfile.TemporaryDirectory() as tmp, patch.object(luna, "build_opener") as opener, \
                patch.object(luna, "get_key", return_value="offline-test-value") as key:
            send = opener.return_value.open
            send.side_effect = [fixture("A"), TimeoutError(), fixture("unexpected")]
            with self.assertRaises(TimeoutError):
                luna.run(pairs, Path(tmp))
            report = luna.run(pairs, Path(tmp))
            self.assertEqual(luna.run(pairs, Path(tmp)), report)
            self.assertEqual((send.call_count, key.call_count), (3, 2))
            self.assertEqual(report["baseline_held_out"]["invalid_format"], 1)
            self.assertEqual(report["baseline_held_out"]["correct"], 1)
            self.assertAlmostEqual(report["estimated_usd"], 2 * (10 + 1 + 15) / 1e6)
            for path in Path(tmp).glob("*.json"):
                self.assertNotIn("offline-test-value", path.read_text())


if __name__ == "__main__":
    unittest.main()
