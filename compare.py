"""Reproduce the five-model SciFact comparison offline, including review routing."""

import argparse
import csv
from collections import Counter
import io
import json
import math
from pathlib import Path
from types import SimpleNamespace

import eval as pilot


ROOT = Path(__file__).resolve().parent
PILOT = ROOT / "runs/scifact-v1"
OUT = ROOT / "runs/comparison"
# Keep the original Jev and Gemma files in place. All models use one manifest.
RUNS = {
    "jev": (PILOT, "jev"),
    "gemma4-12b": (PILOT, "baseline"),
    "qwen35-4b": (OUT, "qwen35-4b"),
    "qwen36-36b": (OUT, "qwen36-36b"),
    "luna-low": (OUT, "luna-low"),
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sample(data):
    protocol = read(PILOT / "protocol.json")
    if (protocol["baseline_prompt"] != pilot.BASELINE_PROMPT
            or protocol["baseline_codes"] != pilot.CODES
            or protocol["labels"] != pilot.LABELS or protocol["task"] != pilot.TASK):
        raise ValueError("The classifier prompt or label mapping has changed")
    tune, held = pilot.scoring_pairs(SimpleNamespace(output=PILOT, data=data))
    for pairs, n in ((tune, 15), (held, 30)):
        if Counter(p.gold for p in pairs) != {label: n for label in pilot.LABELS}:
            raise ValueError("Unexpected class balance")
        if len({(p.claim_id, p.doc_id) for p in pairs}) != len(pairs):
            raise ValueError("Duplicate claim/document pair")
    for key in ("claim_id", "doc_id"):
        if {getattr(p, key) for p in tune} & {getattr(p, key) for p in held}:
            raise ValueError("Tuning and evaluation overlap")
    return protocol, tune, held


def luna_cost(row, rates):
    cached = row["cached_tokens"]
    if not 0 <= cached <= row["input_tokens"]:
        raise ValueError("Invalid cached token count")
    return ((row["input_tokens"] - cached) * rates["input"]
            + cached * rates["cached_input"] + row["output_tokens"] * rates["output"]) / 1e6


def validate_rows(path, pairs, model, settings):
    rows = pilot.load_rows(path, pairs)
    if len(rows) != len(pairs):
        raise ValueError(f"Incomplete run in {path.name}")
    for row in rows:
        if model == "luna-low":
            expected = settings["params"]["model"]
            cost = luna_cost(row, settings["usd_per_million"])
        else:
            expected = settings["model"]
            cost = (row["input_tokens"] * settings["input_usd_per_million"] / 1e6
                    if model == "jev" else None)
        if row["model"] != expected:
            raise ValueError(f"Wrong model in {path.name}")
        if cost is None:
            if row["cost_usd"] is not None:
                raise ValueError("Local compute cost was not measured")
        elif row["cost_usd"] is None or not math.isclose(cost, row["cost_usd"], abs_tol=1e-13):
            raise ValueError(f"Token and price mismatch in {path.name}")
    return rows


def compare(data):
    protocol, tune, held = sample(data)
    tuning = validate_rows(PILOT / "jev-tune.json", tune, "jev", read(PILOT / "jev-settings.json"))
    threshold = pilot.choose_threshold(tuning, protocol["target"], protocol["min_accepted"])
    original = read(PILOT / "report.json")
    if threshold is None or threshold != original["threshold"] or not original["threshold_frozen"]:
        raise ValueError("Tuning no longer reproduces the original review policy")
    predictions, metrics = {}, {}
    for model, (folder, prefix) in RUNS.items():
        settings = read(folder / f"{prefix}-settings.json")
        rows = validate_rows(folder / f"{prefix}-held-out.json", held, model, settings)
        predictions[model] = rows
        score = pilot.evaluate(rows, threshold=threshold, jev_policy=(model == "jev"))
        if model in ("jev", "gemma4-12b") and score != original[prefix + "_held_out"]:
            raise ValueError("The pilot scores have changed")
        positive = [r for r in rows if r["pred"] == "SUPPORTS"]
        score["all_supports"] = dict(predicted=len(positive), correct=pilot.correct(positive),
                                     precision=pilot.correct(positive) / len(positive) if positive else None)
        score["predicted_nei"] = sum(r["pred"] == "NEI" for r in rows)
        score["correct_by_label"] = {k: score["confusion"][k][k] for k in pilot.LABELS}
        if model == "luna-low":
            score["truncated"] = sum(r["finish_reason"] == "length" for r in rows)
        if score["cost_per_1000_usd"] is not None:
            score["estimated_usd"] = sum(r["cost_usd"] for r in rows)
        metrics[model] = score

    table = io.StringIO()
    writer = csv.writer(table, lineterminator="\n")
    writer.writerow(["claim_id", "doc_id", "reference", *RUNS, "jev_probability", "jev_route"])
    for i, pair in enumerate(held):
        prob = predictions["jev"][i]["p"]
        writer.writerow([pair.claim_id, pair.doc_id, pair.gold,
                         *(predictions[k][i]["pred"] for k in RUNS),
                         prob, "auto" if prob >= threshold else "review"])
    return dict(n=len(held), threshold=threshold, models=metrics), table.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Verify source hashes and reconstruct the sample")
    parser.add_argument("--write", action="store_true", help="Regenerate report.json and pairs.csv")
    args = parser.parse_args()
    if args.data is not None and not args.data.is_dir():
        parser.error("Missing --data directory")
    report, csv_text = compare(args.data or ROOT / "data")
    if args.write:
        pilot.save(OUT / "report.json", report)
        (OUT / "pairs.csv").write_text(csv_text, encoding="utf-8")
    if read(OUT / "report.json") != report or (OUT / "pairs.csv").read_text() != csv_text:
        raise SystemExit("Results differ from the checked-in comparison")
    print("Model          Correct   Macro F1   SUPPORTS / REFUTES / NEI correct")
    for name, row in report["models"].items():
        by_label = " / ".join(str(x) for x in row["correct_by_label"].values())
        print(f"{name:<14} {row['correct']}/{row['n']}     {row['macro_f1']:.4f}     {by_label}")


if __name__ == "__main__":
    main()
