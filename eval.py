"""Compare document-level claim verification on a fixed SciFact subset."""

import argparse
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import fcntl
import getpass
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import statistics
import sys
import tempfile
from time import perf_counter, sleep
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


LABELS = {
    "SUPPORTS": "The abstract provides evidence for the claim, including its qualifiers.",
    "REFUTES": "The abstract provides evidence that contradicts the claim.",
    "NEI": "The abstract contains insufficient evidence to support or refute the claim.",
}
GOLD_LABELS = {"SUPPORT": "SUPPORTS", "CONTRADICT": "REFUTES"}
CODES = dict(zip("ABC", LABELS))
TASK = "Decide the relation using only the supplied abstract. Ignore prior knowledge."
BASELINE_PROMPT = (
    TASK + "\n"
    + "\n".join(f"{code}: {LABELS[label]}" for code, label in CODES.items())
    + "\nReply with only A, B, or C."
)
SEED = 42
JEV_MODEL = "jev-1.14.0"
ROOT = Path(__file__).resolve().parent
LOCAL_BASELINE_URL = "http://127.0.0.1:11434/v1"
JEV_INPUT_RATE = 0.042  # USD per million input tokens, Jev 1.14


def load_local_keys(path):
    """Read plain KEY=value assignments without evaluating shell expressions."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        name, _, value = line.partition("=")
        name = name.strip()
        if name not in {"TYPESAFE_API_KEY", "BASELINE_API_KEY"}:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        if value:
            os.environ.setdefault(name, value)


@dataclass(frozen=True)
class Pair:
    claim_id: int
    doc_id: int
    gold: str
    claim: str
    abstract: str

    def state(self):
        return {"claim": self.claim, "abstract": self.abstract}


def read_jsonl(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def make_pairs(claims, corpus):
    pairs = []
    for row in claims:
        for doc in sorted(set(row["cited_doc_ids"])):
            evidence = row["evidence"].get(str(doc))
            gold = GOLD_LABELS[evidence[0]["label"]] if evidence else "NEI"
            pairs.append(Pair(row["id"], doc, gold, row["claim"], corpus[doc]))
    return pairs


def sample(pairs, per_label):
    rng = random.Random(SEED)
    picked = []
    for label in LABELS:
        eligible = sorted((p for p in pairs if p.gold == label), key=lambda p: (p.claim_id, p.doc_id))
        if not eligible:
            raise ValueError(f"No eligible pairs for {label}")
        picked.extend(rng.sample(eligible, min(per_label, len(eligible))))
    rng.shuffle(picked)
    return picked


def select_data(directory):
    paths = {name: directory / f"{name}.jsonl" for name in ("corpus", "claims_train", "claims_dev")}
    corpus = {doc["doc_id"]: " ".join(doc["abstract"]) for doc in read_jsonl(paths["corpus"])}
    held_out = sample(make_pairs(read_jsonl(paths["claims_dev"]), corpus), 30)
    held_claims = {pair.claim_id for pair in held_out}
    held_docs = {pair.doc_id for pair in held_out}
    train = make_pairs(read_jsonl(paths["claims_train"]), corpus)
    tune = sample([p for p in train if p.claim_id not in held_claims and p.doc_id not in held_docs], 15)
    hashes = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()}
    return tune, held_out, hashes


class RefuseRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def call_json(url, key, payload):
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    request = Request(url, headers=headers, data=json.dumps(payload).encode())
    start = perf_counter()
    for attempt in range(3):
        try:
            with build_opener(RefuseRedirects).open(request, timeout=120) as response:
                result = json.load(response)
            result["_eval_http_attempts"] = attempt + 1
            return result, (perf_counter() - start) * 1000
        except HTTPError as exc:
            retryable = exc.code == 429 or 500 <= exc.code < 600
            if not retryable or attempt == 2:
                raise RuntimeError(f"{urlsplit(url).netloc} returned HTTP {exc.code}; progress saved") from None
            retry_after = exc.headers.get("Retry-After", "")
            delay = min(float(retry_after), 60) if retry_after.isdigit() else 2 ** attempt
        except (URLError, TimeoutError):
            if attempt == 2:
                raise RuntimeError(f"Could not reach {urlsplit(url).netloc}; progress saved") from None
            delay = 2 ** attempt
        print(f"Request interrupted; retrying in {delay}s", file=sys.stderr, flush=True)
        sleep(delay)


def jev(pair, args):
    payload = {"model": JEV_MODEL, "state": pair.state(), "questions": {
        "verdict": {"type": "choice", "instructions": TASK, "criteria": LABELS},
    }}
    response, elapsed = call_json("https://api.typesafe.ai/v1/systemone", os.environ["TYPESAFE_API_KEY"], payload)
    answer = response["answers"]["verdict"]
    label = answer["choice"]
    probability = float(answer["probabilities"][label])
    if label not in LABELS or not 0 <= probability <= 1:
        raise ValueError("Unexpected Jev choice or probability")
    if response.get("model", JEV_MODEL) != JEV_MODEL:
        raise ValueError("Jev returned a different model version")
    usage = response.get("usage") or {}
    tokens = usage.get("input_tokens")
    return dict(pred=label, p=probability, latency_ms=elapsed, input_tokens=tokens,
                output_tokens=usage.get("output_tokens"), model=response.get("model", JEV_MODEL),
                http_attempts=response["_eval_http_attempts"],
                cost_usd=tokens * JEV_INPUT_RATE / 1e6 if tokens is not None else None)


def baseline(pair, args):
    payload = {
        "model": args.baseline_model,
        "messages": [{"role": "system", "content": BASELINE_PROMPT},
                     {"role": "user", "content": json.dumps(pair.state(), ensure_ascii=False)}],
        "temperature": 0,
    }
    if args.baseline_reasoning_effort is not None:
        payload["reasoning_effort"] = args.baseline_reasoning_effort
    local = urlsplit(args.baseline_url).hostname in {"localhost", "127.0.0.1", "::1"}
    key = None if local else os.getenv("BASELINE_API_KEY")
    response, elapsed = call_json(args.baseline_url.rstrip("/") + "/chat/completions", key, payload)
    content = response["choices"][0]["message"]["content"]
    label = CODES.get(content.strip()) if isinstance(content, str) else None
    usage = response.get("usage") or {}
    tokens_in, tokens_out = usage.get("prompt_tokens"), usage.get("completion_tokens")
    cost = None
    if None not in (tokens_in, tokens_out, args.baseline_in_rate, args.baseline_out_rate):
        cost = (tokens_in * args.baseline_in_rate + tokens_out * args.baseline_out_rate) / 1e6
    return dict(pred=label or "INVALID", p=None, latency_ms=elapsed, cost_usd=cost,
                http_attempts=response["_eval_http_attempts"],
                input_tokens=tokens_in, output_tokens=tokens_out, model=response.get("model", args.baseline_model))


def load_rows(path, pairs):
    rows = json.loads(path.read_text()) if path.exists() else []
    if not isinstance(rows, list) or len(rows) > len(pairs):
        raise ValueError(f"Invalid checkpoint in {path.name}")
    for pair, row in zip(pairs, rows):
        if [row.get(k) for k in ("claim_id", "doc_id", "gold")] != [pair.claim_id, pair.doc_id, pair.gold]:
            raise ValueError(f"Checkpoint does not match manifest in {path.name}")
        if row.get("pred") not in (*LABELS, "INVALID") or not isinstance(row.get("model"), str):
            raise ValueError(f"Invalid prediction in {path.name}")
        latency = row.get("latency_ms")
        if not isinstance(latency, (int, float)) or not math.isfinite(latency) or latency < 0:
            raise ValueError(f"Invalid latency in {path.name}")
        probability = row.get("p")
        if probability is not None and (not isinstance(probability, (int, float)) or not 0 <= probability <= 1):
            raise ValueError(f"Invalid probability in {path.name}")
        if path.name.startswith("jev-") and (probability is None or row["pred"] not in LABELS):
            raise ValueError(f"Missing Jev choice or probability in {path.name}")
    return rows


def predict(pairs, backend, args, checkpoint=None):
    rows = load_rows(checkpoint, pairs) if checkpoint else []
    for index, pair in enumerate(pairs[len(rows):], len(rows) + 1):
        try:
            result = backend(pair, args)
        except (KeyError, IndexError, TypeError, ValueError, RuntimeError) as exc:
            message = str(exc) if type(exc) is RuntimeError else "unexpected provider response"
            raise RuntimeError(f"{backend.__name__} stopped at {index}/{len(pairs)}: {message}") from None
        rows.append(dict(claim_id=pair.claim_id, doc_id=pair.doc_id, gold=pair.gold, **result))
        if checkpoint:
            save(checkpoint, rows)
            print(f"{backend.__name__}: {index}/{len(pairs)} saved", file=sys.stderr, flush=True)
    return rows


def correct(rows):
    return sum(row["pred"] == row["gold"] for row in rows)


def accepted(rows, threshold):
    return [row for row in rows if row["p"] >= threshold] if threshold is not None else []


def choose_threshold(rows, target, minimum):
    for threshold in sorted({row["p"] for row in rows}):
        subset = accepted(rows, threshold)
        if len(subset) >= minimum and correct(subset) / len(subset) >= target:
            return threshold
    return None


def evaluate(rows, *, threshold=None, jev_policy=False):
    if not rows:
        raise ValueError("Cannot evaluate an empty sample")
    predictions = (*LABELS, "INVALID")
    counts = Counter((r["gold"], r["pred"]) for r in rows)
    f1s = []
    for label in LABELS:
        tp = counts[label, label]
        actual = sum(counts[label, p] for p in predictions)
        predicted = sum(counts[g, label] for g in LABELS)
        f1s.append(2 * tp / (actual + predicted) if actual + predicted else 0)
    latency = sorted(row["latency_ms"] for row in rows)
    costs = [row["cost_usd"] for row in rows]
    report = dict(n=len(rows), correct=correct(rows), accuracy=correct(rows) / len(rows),
                  macro_f1=statistics.mean(f1s), models=sorted({r["model"] for r in rows}),
                  confusion={g: {p: counts[g, p] for p in predictions} for g in LABELS},
                  invalid_format=sum(r["pred"] == "INVALID" for r in rows),
                  http_attempts=sum(r.get("http_attempts", 1) for r in rows),
                  p50_ms=statistics.median(latency), p95_ms=latency[math.ceil(0.95 * len(latency)) - 1],
                  cost_per_1000_usd=None if None in costs else sum(costs) / len(costs) * 1000)
    if jev_policy:
        auto = accepted(rows, threshold)
        supports = [r for r in auto if r["pred"] == "SUPPORTS"]
        report.update(coverage=len(auto) / len(rows), accepted=len(auto), review=len(rows) - len(auto),
                      accepted_correct=correct(auto), selective_accuracy=correct(auto) / len(auto) if auto else None,
                      accepted_supports=len(supports),
                      supports_precision=correct(supports) / len(supports) if supports else None)
    return report


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(data, indent=2, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as target:
        target.write(content)
        target.flush()
        os.fsync(target.fileno())
    os.replace(target.name, path)


def freeze(path, value):
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError(f"Run settings changed ({path.name}); use a new --output directory")
    else:
        save(path, value)


@contextmanager
def run_lock(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another process is using this output directory") from None
        yield


def sample_manifest(tune, held, hashes):
    return {"seed": SEED, "source_sha256": hashes,
            "tune": [[p.claim_id, p.doc_id, p.gold] for p in tune],
            "held_out": [[p.claim_id, p.doc_id, p.gold] for p in held]}


def scoring_pairs(args):
    """Re-score saved predictions using only the archived IDs and reference labels."""
    manifest = json.loads((args.output / "manifest.json").read_text())
    if args.data.is_dir():
        tune, held, hashes = select_data(args.data)
        if sample_manifest(tune, held, hashes) != manifest:
            raise ValueError("Source data or sample differs from the frozen manifest")
        return tune, held
    tune = [Pair(*entry, "", "") for entry in manifest["tune"]]
    held = [Pair(*entry, "", "") for entry in manifest["held_out"]]
    return tune, held


def prepare_run(args):
    tune, held, hashes = select_data(args.data)
    freeze(args.output / "manifest.json", sample_manifest(tune, held, hashes))
    protocol = dict(task=TASK, labels=LABELS, baseline_codes=CODES, baseline_prompt=BASELINE_PROMPT,
                    jev_model=JEV_MODEL, target=args.target, min_accepted=args.min_accepted)
    freeze(args.output / "protocol.json", protocol)
    environment = args.output / "environment.json"
    if not environment.exists():
        save(environment, dict(created_utc=datetime.now(timezone.utc).isoformat(),
                               system=platform.system(), release=platform.release(),
                               architecture=platform.machine(), python=platform.python_version()))
    return tune, held


def pin_baseline(args):
    settings = dict(model=args.baseline_model, revision=args.baseline_revision,
                    base_url=args.baseline_url.rstrip("/"), temperature=0,
                    reasoning_effort=args.baseline_reasoning_effort,
                    input_usd_per_million=args.baseline_in_rate, output_usd_per_million=args.baseline_out_rate)
    if settings["base_url"] == LOCAL_BASELINE_URL:
        with build_opener(RefuseRedirects).open("http://127.0.0.1:11434/api/tags", timeout=10) as response:
            models = json.load(response)["models"]
        model = next((m for m in models if m["name"] == args.baseline_model), None)
        if model is None:
            raise ValueError(f"Local model {args.baseline_model} is not installed")
        if args.baseline_revision and args.baseline_revision != model["digest"]:
            raise ValueError("Installed baseline digest differs from --baseline-revision")
        settings.update(revision=model["digest"], details=model.get("details"))
        with build_opener(RefuseRedirects).open("http://127.0.0.1:11434/api/version", timeout=10) as response:
            settings["ollama_version"] = json.load(response)["version"]
    else:
        # A custom provider may embed credentials in its URL path.
        settings["base_url"] = urlsplit(args.baseline_url).hostname
        settings["endpoint_sha256"] = hashlib.sha256(args.baseline_url.rstrip("/").encode()).hexdigest()
    freeze(args.output / "baseline-settings.json", settings)


def score_run(args, tune, held):
    protocol = json.loads((args.output / "protocol.json").read_text())
    tune_rows = load_rows(args.output / "jev-tune.json", tune)
    jev_rows = load_rows(args.output / "jev-held-out.json", held)
    baseline_rows = load_rows(args.output / "baseline-held-out.json", held)
    threshold_ready = len(tune_rows) == len(tune)
    threshold = choose_threshold(tune_rows, protocol["target"], protocol["min_accepted"]) if threshold_ready else None
    if jev_rows and not threshold_ready:
        raise ValueError("Held-out Jev answers require a complete tuning run")
    report = dict(complete=len(jev_rows) == len(held) and len(baseline_rows) == len(held) and threshold_ready,
                  target_selective_accuracy=protocol["target"], min_tune_accepted=protocol["min_accepted"],
                  threshold=threshold, threshold_frozen=threshold_ready,
                  progress=dict(jev_tune=len(tune_rows), jev_held_out=len(jev_rows),
                                baseline_held_out=len(baseline_rows), expected_tune=len(tune), expected_held_out=len(held)))
    if threshold_ready:
        report["jev_tune"] = evaluate(tune_rows, threshold=threshold, jev_policy=True)
    if len(jev_rows) == len(held) and threshold_ready:
        report["jev_held_out"] = evaluate(jev_rows, threshold=threshold, jev_policy=True)
        accuracy = report["jev_held_out"]["selective_accuracy"]
        report["held_out_target_met"] = accuracy >= protocol["target"] if accuracy is not None else None
        review = [
            {key: row[key] for key in ("claim_id", "doc_id", "pred", "p")}
            for row in jev_rows if threshold is None or row["p"] < threshold
        ]
        save(args.output / "review.json", review)
    if len(baseline_rows) == len(held):
        report["baseline_held_out"] = evaluate(baseline_rows)
    for backend in ("jev", "baseline"):
        path = args.output / f"{backend}-settings.json"
        if path.exists():
            report[f"{backend}_settings"] = json.loads(path.read_text())
    save(args.output / "report.json", report)
    render_summary(args.output, report)
    return report


def percent(value):
    return "undefined" if value is None else f"{value:.1%}"


def render_summary(directory, report):
    progress = report["progress"]
    status = "Complete comparison" if report["complete"] else "Partial run. Comparison pending."
    lines = [
        "# SciFact verification results", "", status, "",
        f"Jev tuning {progress['jev_tune']}/{progress['expected_tune']} · "
        f"Jev evaluation {progress['jev_held_out']}/{progress['expected_held_out']} · "
        f"Baseline evaluation {progress['baseline_held_out']}/{progress['expected_held_out']}",
        "", "| Model | Correct | Accuracy | Macro F1 | p50 | p95 | USD per 1,000 checks |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key in ("jev_held_out", "baseline_held_out"):
        if key not in report:
            continue
        metric = report[key]
        cost = metric["cost_per_1000_usd"]
        price = f"${cost:.6f}" if cost is not None else "Unmeasured"
        settings = report.get("baseline_settings", {})
        if key == "baseline_held_out" and settings.get("base_url") == LOCAL_BASELINE_URL:
            price = "$0 API fee, compute unmeasured"
        models = ", ".join(metric["models"])
        lines.append(
            f"| {models} | {metric['correct']}/{metric['n']} | {metric['accuracy']:.1%} | "
            f"{metric['macro_f1']:.4f} | {metric['p50_ms']:.0f} ms | {metric['p95_ms']:.0f} ms | {price} |"
        )
    if "jev_held_out" in report:
        metric = report["jev_held_out"]
        lines += ["", "## Jev review policy", ""]
        if report["threshold"] is None:
            lines.append("No threshold met the tuning requirements. All pairs go to review.")
        else:
            lines.append(
                f"At a frozen threshold of {report['threshold']}, Jev accepted "
                f"{metric['accepted']}/{metric['n']} checks ({metric['coverage']:.1%}) "
                f"and routed {metric['review']} to review."
            )
            if metric["accepted"]:
                outcome = "met" if report["held_out_target_met"] else "missed"
                lines.append(
                    f"Of the accepted checks, {metric['accepted_correct']} were correct "
                    f"({percent(metric['selective_accuracy'])}). This {outcome} the "
                    f"{report['target_selective_accuracy']:.0%} target on held-out data."
                )
            else:
                lines.append("No held-out checks qualified, so selective accuracy is undefined.")
            lines.append(
                f"Precision on {metric['accepted_supports']} automatic SUPPORTS predictions "
                f"was {percent(metric['supports_precision'])}."
            )
    lines += ["", "## Errors by reference label", "",
              "| Model | Reference | SUPPORTS | REFUTES | NEI | Invalid |", "|---|---|---:|---:|---:|---:|"]
    for key in ("jev_held_out", "baseline_held_out"):
        if key in report:
            model = ", ".join(report[key]["models"])
            for label, counts in report[key]["confusion"].items():
                cells = " | ".join(str(counts[pred]) for pred in (*LABELS, "INVALID"))
                lines.append(f"| {model} | {label} | {cells} |")
    lines += ["", "Rows show the reference label. Columns show the predicted label.",
              "", "See the [protocol](protocol.json), [sample](manifest.json) and [full metrics](report.json)."]
    notes = directory / "review-notes.json"
    if notes.exists():
        lines += ["", "## Selected disagreements", ""]
        for case, note in json.loads(notes.read_text()).items():
            backend, claim, doc = case.split(":")
            lines.append(f"- **{backend.capitalize()} · claim {claim}, document {doc}.** {note}")
    (directory / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def smoke_pair():
    return Pair(0, 0, "SUPPORTS", "The trial enrolled 100 people.", "A total of 100 people took part in the trial.")


def run_jev(args, tune, held):
    tune_path = args.output / "jev-tune.json"
    held_path = args.output / "jev-held-out.json"
    pending = len(load_rows(tune_path, tune)) < len(tune) or len(load_rows(held_path, held)) < len(held)
    if pending and not os.getenv("TYPESAFE_API_KEY"):
        if not sys.stdin.isatty():
            raise ValueError("Set TYPESAFE_API_KEY locally or run interactively")
        key = getpass.getpass("Jev API key (hidden): ").strip()
        if not key:
            raise ValueError("The Jev key is empty")
        os.environ["TYPESAFE_API_KEY"] = key
    settings = dict(model=JEV_MODEL, input_usd_per_million=JEV_INPUT_RATE,
                    output_usd_per_million=0, pricing_source="https://docs.typesafe.ai/models")
    freeze(args.output / "jev-settings.json", settings)
    predict(tune, jev, args, tune_path)
    score_run(args, tune, held)
    predict(held, jev, args, held_path)


def needs_baseline(args, held):
    """Reusing a completed baseline requires no running Ollama server."""
    rows = load_rows(args.output / "baseline-held-out.json", held)
    if len(rows) < len(held):
        pin_baseline(args)
        return True
    saved = json.loads((args.output / "baseline-settings.json").read_text())
    if saved["model"] != args.baseline_model or saved["reasoning_effort"] != args.baseline_reasoning_effort:
        raise ValueError("Baseline model or reasoning setting changed. Use a new --output directory.")
    if args.baseline_revision and saved["revision"] != args.baseline_revision:
        raise ValueError("Baseline revision changed. Use a new --output directory.")
    if saved.get("endpoint_sha256"):
        matches = saved["endpoint_sha256"] == hashlib.sha256(args.baseline_url.rstrip("/").encode()).hexdigest()
    else:
        matches = saved["base_url"] == args.baseline_url.rstrip("/")
    if not matches:
        raise ValueError("Baseline endpoint changed. Use a new --output directory.")
    return False


def main():
    load_local_keys(ROOT / ".env")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("offline", "smoke", "baseline-smoke", "prepare", "jev", "compare", "baseline", "score", "run"))
    parser.add_argument("--data", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--target", type=float, default=0.90)
    parser.add_argument("--min-accepted", type=int, default=12)
    parser.add_argument("--baseline-url", default=os.getenv("BASELINE_BASE_URL"))
    parser.add_argument("--baseline-model", default=os.getenv("BASELINE_MODEL"))
    parser.add_argument("--baseline-reasoning-effort", help="Provider reasoning setting, if supported")
    parser.add_argument("--baseline-revision", help="Pinned model revision or digest, if separate from model ID")
    parser.add_argument("--baseline-in-rate", type=float, help="USD per million input tokens")
    parser.add_argument("--baseline-out-rate", type=float, help="USD per million output tokens")
    args = parser.parse_args()
    args.data = args.data or ROOT / "data"
    args.output = args.output or ROOT / "runs/scifact-v1"
    if args.action in {"run", "baseline"}:
        args.baseline_url = args.baseline_url or LOCAL_BASELINE_URL
        args.baseline_model = args.baseline_model or "gemma4:12b"
        args.baseline_reasoning_effort = args.baseline_reasoning_effort or "none"
    if not 0 < args.target <= 1 or args.min_accepted < 1:
        parser.error("Set a target in (0, 1] and a positive minimum")
    rates = (args.baseline_in_rate, args.baseline_out_rate)
    if any(rate is not None and (not math.isfinite(rate) or rate < 0) for rate in rates):
        parser.error("Baseline rates must be finite and nonnegative")
    if args.action == "offline":
        sample_result = [dict(gold="SUPPORTS", pred="SUPPORTS", p=0.9, latency_ms=10, cost_usd=0.001, model="fixture"),
                         dict(gold="NEI", pred="REFUTES", p=0.6, latency_ms=30, cost_usd=0.002, model="fixture")]
        limit = choose_threshold(sample_result, 0.90, 1)
        print(json.dumps({"fixture_only": True, "threshold": limit,
                          **evaluate(sample_result, threshold=limit, jev_policy=True)}, indent=2))
        return
    if args.action == "smoke" and not os.getenv("TYPESAFE_API_KEY"):
        parser.error("Set TYPESAFE_API_KEY in your terminal")
    if args.action == "smoke":
        print(json.dumps(predict([smoke_pair()], jev, args)[0], indent=2))
        return
    if args.action in {"compare", "baseline-smoke", "run", "baseline"}:
        if not args.baseline_url or not args.baseline_model:
            parser.error("Set BASELINE_BASE_URL and BASELINE_MODEL")
        url = urlsplit(args.baseline_url)
        local_http = url.scheme == "http" and url.hostname in {"localhost", "127.0.0.1", "::1"}
        if not (url.hostname and (url.scheme == "https" or local_http)) or url.username or url.password or url.query or url.fragment:
            parser.error("Use a trusted HTTPS baseline base URL or a loopback HTTP endpoint")
    if args.action == "baseline-smoke":
        result = predict([smoke_pair()], baseline, args)[0]
        print(json.dumps(result, indent=2))
        if result["pred"] == "INVALID":
            raise RuntimeError("Baseline smoke test failed: expected a single label (A, B, or C)")
        return
    with run_lock(args.output):
        if args.action == "score":
            tune, held = scoring_pairs(args)
            print(json.dumps(score_run(args, tune, held), indent=2))
            return
        tune, held = prepare_run(args)
        counts = {"tune": Counter(p.gold for p in tune), "held_out": Counter(p.gold for p in held)}
        print(json.dumps(counts), flush=True)
        if args.action == "prepare":
            return
        collect_baseline = args.action in {"compare", "run", "baseline"} and needs_baseline(args, held)
        try:
            if args.action in {"jev", "compare", "run"}:
                run_jev(args, tune, held)
            if collect_baseline:
                predict(held, baseline, args, args.output / "baseline-held-out.json")
        finally:
            report = score_run(args, tune, held)
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError) as error:
        sys.exit(str(error))
