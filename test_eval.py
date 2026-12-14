"""Offline regression checks for resumable runs and evaluation arithmetic."""

import argparse
import io
import json
import os
from pathlib import Path
import tempfile
import sys
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

import eval as pilot


class PilotTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.pairs = [pilot.Pair(1, 11, "SUPPORTS", "a", "a"),
                      pilot.Pair(2, 22, "NEI", "b", "c")]

    def response(self, label):
        return dict(pred=label, p=0.95, latency_ms=10, cost_usd=0.001, model="fixture")

    def test_interruption_preserves_rows_and_resume_skips_completed_calls(self):
        checkpoint = self.directory / "rows.json"
        backend = unittest.mock.Mock(side_effect=[self.response("SUPPORTS"), RuntimeError("network")])
        backend.__name__ = "fixture"
        with self.assertRaises(RuntimeError):
            pilot.predict(self.pairs, backend, None, checkpoint)
        self.assertEqual(len(json.loads(checkpoint.read_text())), 1)
        backend.reset_mock(side_effect=True)
        backend.side_effect = [self.response("NEI")]
        rows = pilot.predict(self.pairs, backend, None, checkpoint)
        self.assertEqual(backend.call_count, 1)
        self.assertEqual(len(rows), 2)
        pilot.predict(self.pairs, backend, None, checkpoint)
        self.assertEqual(backend.call_count, 1)

    def test_changed_manifest_or_prompt_is_rejected(self):
        path = self.directory / "protocol.json"
        pilot.freeze(path, {"prompt": "first"})
        with self.assertRaisesRegex(ValueError, "settings changed"):
            pilot.freeze(path, {"prompt": "changed"})
        self.assertEqual(json.loads(path.read_text()), {"prompt": "first"})
        pilot.save(self.directory / "rows.json", [dict(claim_id=9, doc_id=11, gold="SUPPORTS")])
        with self.assertRaisesRegex(ValueError, "manifest"):
            pilot.load_rows(self.directory / "rows.json", self.pairs)

    def test_metrics_include_invalid_output_as_an_error(self):
        rows = [dict(gold="SUPPORTS", **self.response("SUPPORTS")),
                dict(gold="SUPPORTS", **self.response("INVALID")),
                dict(gold="REFUTES", **self.response("REFUTES")),
                dict(gold="NEI", **self.response("SUPPORTS"))]
        result = pilot.evaluate(rows)
        self.assertEqual(result["correct"], 2)
        self.assertEqual(result["accuracy"], 0.5)
        self.assertEqual(result["macro_f1"], 0.5)
        self.assertEqual(result["invalid_format"], 1)
        self.assertEqual(result["cost_per_1000_usd"], 1)

    def test_threshold_uses_tuning_and_handles_zero_accepted(self):
        rows = [dict(gold="SUPPORTS", **self.response("SUPPORTS")),
                dict(gold="NEI", **{**self.response("REFUTES"), "p": 0.5})]
        threshold = pilot.choose_threshold(rows, 0.9, 1)
        self.assertEqual(threshold, 0.95)
        self.assertIsNone(pilot.choose_threshold(rows, 0.9, 2))
        result = pilot.evaluate(rows, threshold=None, jev_policy=True)
        self.assertEqual(result["coverage"], 0)
        self.assertIsNone(result["selective_accuracy"])
        self.assertIsNone(result["supports_precision"])

    def test_concurrent_writer_is_rejected(self):
        with pilot.run_lock(self.directory):
            with self.assertRaisesRegex(RuntimeError, "Another process"):
                with pilot.run_lock(self.directory):
                    self.fail("Concurrent lock was accepted")

    def test_score_needs_only_saved_answers_and_preserves_partial_status(self):
        pilot.save(self.directory / "protocol.json", dict(target=0.9, min_accepted=1))
        baseline = [dict(claim_id=p.claim_id, doc_id=p.doc_id, gold=p.gold, **self.response(p.gold)) for p in self.pairs]
        pilot.save(self.directory / "baseline-held-out.json", baseline)
        args = argparse.Namespace(output=self.directory)
        partial = pilot.score_run(args, self.pairs, self.pairs)
        self.assertFalse(partial["complete"])
        self.assertEqual(partial["baseline_held_out"]["accuracy"], 1)
        pilot.save(self.directory / "jev-tune.json", baseline)
        pilot.save(self.directory / "jev-held-out.json", baseline)
        complete = pilot.score_run(args, self.pairs, self.pairs)
        self.assertTrue(complete["complete"])
        self.assertEqual(complete["jev_held_out"]["coverage"], 1)
        self.assertEqual((self.directory / "README.md").read_text().count("Complete comparison"), 1)

    def test_temporary_http_failure_retries_but_auth_failure_stops(self):
        opener = unittest.mock.Mock()
        opener.open.side_effect = [HTTPError("https://example.test", 429, "limit", {}, None),
                                   io.BytesIO(b'{"ok": true}')]
        with patch.object(pilot, "build_opener", return_value=opener), patch.object(pilot, "sleep"):
            response, elapsed = pilot.call_json("https://example.test", None, {})
        self.assertEqual(response["_eval_http_attempts"], 2)
        self.assertGreaterEqual(elapsed, 0)
        opener.open.reset_mock(side_effect=True)
        opener.open.side_effect = HTTPError("https://example.test", 401, "auth", {}, None)
        with patch.object(pilot, "build_opener", return_value=opener), patch.object(pilot, "sleep"):
            with self.assertRaisesRegex(RuntimeError, "HTTP 401"):
                pilot.call_json("https://example.test", None, {})
        self.assertEqual(opener.open.call_count, 1)

    def test_cli_reuses_baseline_when_jev_is_added_and_rescores_offline(self):
        data = self.directory / "data"
        data.mkdir()
        corpus, train, held = [], [], []
        for index in range(1, 7):
            doc_id = index + 100
            corpus.append(dict(doc_id=doc_id, abstract=[f"Abstract {index}"]))
            label = ("SUPPORT", "CONTRADICT", None)[(index - 1) % 3]
            evidence = {str(doc_id): [dict(label=label, sentences=[0])]} if label else {}
            claim = dict(id=index, claim=f"Claim {index}", cited_doc_ids=[doc_id], evidence=evidence)
            (train if index <= 3 else held).append(claim)
        for name, rows in (("corpus", corpus), ("claims_train", train), ("claims_dev", held)):
            (data / f"{name}.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        output = self.directory / "run"
        flags = ["--data", str(data), "--output", str(output), "--min-accepted", "1",
                 "--baseline-url", "https://example.test/v1", "--baseline-model", "fixture",
                 "--baseline-reasoning-effort", "none"]
        baseline = unittest.mock.Mock(side_effect=lambda pair, args: self.response(pair.gold))
        baseline.__name__ = "baseline"
        jev = unittest.mock.Mock(side_effect=lambda pair, args: self.response(pair.gold))
        jev.__name__ = "jev"
        fixture_key = "fixture-" + self.directory.name
        with patch.object(pilot, "baseline", baseline), patch.object(pilot, "jev", jev), patch("sys.stdout", io.StringIO()):
            with patch.dict(os.environ, {}, clear=True), patch.object(sys, "argv", ["eval.py", "baseline", *flags]):
                pilot.main()
            self.assertEqual(baseline.call_count, 3)
            self.assertEqual(jev.call_count, 0)
            with patch.dict(os.environ, {"TYPESAFE_API_KEY": fixture_key}, clear=True), patch.object(sys, "argv", ["eval.py", "compare", *flags]):
                pilot.main()
            self.assertEqual(baseline.call_count, 3)
            self.assertEqual(jev.call_count, 6)
            with patch.dict(os.environ, {}, clear=True), patch.object(sys, "argv", ["eval.py", "score", *flags]):
                pilot.main()
            self.assertEqual(jev.call_count, 6)
        report = json.loads((output / "report.json").read_text())
        self.assertTrue(report["complete"])
        self.assertEqual(json.loads((output / "review.json").read_text()), [])
        for path in output.rglob("*"):
            if path.is_file():
                self.assertNotIn(fixture_key, path.read_text())
        # A fresh clone can validate the checked-in run with no corpus and no network.
        with patch.object(pilot, "build_opener", side_effect=AssertionError("unexpected network")), \
                patch.object(sys, "argv", ["eval.py", "score", "--data", str(self.directory / "missing"),
                                           "--output", str(output)]), patch("sys.stdout", io.StringIO()):
            pilot.main()
        self.assertEqual(report, json.loads((output / "report.json").read_text()))

    def test_dotenv_only_loads_expected_keys_and_preserves_shell_values(self):
        path = self.directory / ".env"
        path.write_text("# local config\nTYPESAFE_API_KEY='local'\nBASELINE_API_KEY=example\nOTHER=ignored\n")
        with patch.dict(os.environ, {"BASELINE_API_KEY": "shell"}, clear=True):
            pilot.load_local_keys(path)
            self.assertEqual(dict(os.environ), {"TYPESAFE_API_KEY": "local", "BASELINE_API_KEY": "shell"})

    def test_low_confidence_is_routed_to_review_even_when_correct(self):
        pilot.save(self.directory / "protocol.json", dict(target=0.9, min_accepted=1))
        rows = [dict(claim_id=p.claim_id, doc_id=p.doc_id, gold=p.gold, **self.response(p.gold))
                for p in self.pairs]
        pilot.save(self.directory / "jev-tune.json", rows)
        rows[0]["p"] = 0.6
        pilot.save(self.directory / "jev-held-out.json", rows)
        report = pilot.score_run(argparse.Namespace(output=self.directory), self.pairs, self.pairs)
        self.assertEqual(report["jev_held_out"]["coverage"], 0.5)
        self.assertEqual(report["jev_held_out"]["accepted_correct"], 1)
        self.assertEqual(json.loads((self.directory / "review.json").read_text()),
                         [{"claim_id": 1, "doc_id": 11, "pred": "SUPPORTS", "p": 0.6}])

    def test_saved_local_baseline_can_be_reused_with_ollama_offline(self):
        settings = dict(base_url=pilot.LOCAL_BASELINE_URL, model="fixture", reasoning_effort="none",
                        revision="model-digest")
        pilot.save(self.directory / "baseline-settings.json", settings)
        rows = [dict(claim_id=p.claim_id, doc_id=p.doc_id, gold=p.gold, **self.response(p.gold))
                for p in self.pairs]
        pilot.save(self.directory / "baseline-held-out.json", rows)
        args = argparse.Namespace(output=self.directory, baseline_url=pilot.LOCAL_BASELINE_URL,
                                  baseline_model="fixture", baseline_revision=None, baseline_reasoning_effort="none")
        with patch.object(pilot, "build_opener", side_effect=AssertionError("unexpected network")):
            self.assertFalse(pilot.needs_baseline(args, self.pairs))
            args.baseline_revision = "different-digest"
            with self.assertRaisesRegex(ValueError, "revision"):
                pilot.needs_baseline(args, self.pairs)

    def test_nonfinite_cached_probability_is_rejected(self):
        row = dict(claim_id=1, doc_id=11, gold="SUPPORTS", **self.response("SUPPORTS"))
        row["p"] = float("nan")
        path = self.directory / "rows.json"
        path.write_text(json.dumps([row]))
        with self.assertRaisesRegex(ValueError, "probability"):
            pilot.load_rows(path, self.pairs)


if __name__ == "__main__":
    unittest.main()
