"""Replay the GPT-6 Luna follow-up on the published sample. Network use requires --run."""

import argparse
import getpass
import json
import os
from pathlib import Path
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, build_opener
import warnings

import compare
import eval as pilot


ENDPOINT = "https://api.openai.com/v1/chat/completions"
PARAMS = dict(model="gpt-6-luna", reasoning_effort="low", max_completion_tokens=2048,
              service_tier="default", store=False)
RATES = dict(input=0.10, cached_input=0.01, output=0.50)
SETTINGS = dict(endpoint=ENDPOINT, params=PARAMS, usd_per_million=RATES,
                pricing="https://developers.openai.com/api/docs/models/gpt-6-luna")


def get_key():
    key = os.getenv("OPENAI_API_KEY", "").strip()
    local = pilot.ROOT / ".env"
    if not key and local.is_file():
        for line in local.read_text(encoding="utf-8").splitlines():
            name, _, value = line.partition("=")
            if name.strip() == "OPENAI_API_KEY":
                key = value.strip().strip("'\"")
                break
    if not key:
        if not sys.stdin.isatty():
            raise RuntimeError("Run in a terminal or set OPENAI_API_KEY")
        with warnings.catch_warnings():
            warnings.simplefilter("error", getpass.GetPassWarning)
            key = getpass.getpass("OpenAI API key (hidden): ").strip()
    if not key or not key.isascii() or not key.isprintable() or " " in key:
        raise RuntimeError("Missing or invalid API key")
    return key


def payload(pair):
    return {**PARAMS, "messages": [
        {"role": "system", "content": pilot.BASELINE_PROMPT},
        {"role": "user", "content": json.dumps(pair.state(), ensure_ascii=False)},
    ]}


def request_one(pair, key):
    req = Request(ENDPOINT, data=json.dumps(payload(pair)).encode(),
                  headers={"Content-Type": "application/json", "Authorization": "Bearer " + key})
    start = time.perf_counter()
    with build_opener(pilot.RefuseRedirects).open(req, timeout=120) as response:
        result = json.load(response)
    elapsed = (time.perf_counter() - start) * 1000
    model = result["model"]
    if model != PARAMS["model"] and not model.startswith(PARAMS["model"] + "-"):
        raise RuntimeError("Unexpected response model")
    choice, usage = result["choices"][0], result["usage"]
    reply = choice["message"].get("content")
    code = reply.strip() if isinstance(reply, str) else ""
    row = dict(claim_id=pair.claim_id, doc_id=pair.doc_id, gold=pair.gold,
               pred=pilot.CODES.get(code, "INVALID"), p=None, model=model, latency_ms=elapsed,
               input_tokens=usage["prompt_tokens"], output_tokens=usage["completion_tokens"],
               cached_tokens=(usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0,
               reasoning_tokens=(usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
               finish_reason=choice.get("finish_reason"), http_attempts=1)
    row["cost_usd"] = compare.luna_cost(row, RATES)
    return row


def run(pairs, output):
    path = output / "baseline-held-out.json"
    with pilot.run_lock(output):
        for name in ("manifest.json", "protocol.json"):
            pilot.freeze(output / name, compare.read(compare.PILOT / name))
        pilot.freeze(output / "baseline-settings.json", SETTINGS)
        rows = pilot.load_rows(path, pairs)
        if len(rows) < len(pairs):
            print(f"Sending {len(pairs) - len(rows)} requests to OpenAI.")
            key = get_key()
            for pair in pairs[len(rows):]:
                row = request_one(pair, key)
                if rows and rows[0]["model"] != row["model"]:
                    raise RuntimeError("Model changed during the run")
                rows.append(row)
                pilot.save(path, rows)
                print(f"{len(rows)}/{len(pairs)} saved", flush=True)
        report = dict(complete=True, baseline_held_out=pilot.evaluate(rows), settings=SETTINGS,
                      estimated_usd=sum(r["cost_usd"] for r in rows),
                      truncated=sum(r["finish_reason"] == "length" for r in rows))
        pilot.save(output / "report.json", report)
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=pilot.ROOT / "data")
    parser.add_argument("--run", action="store_true", help="Make paid requests and save checkpoints")
    args = parser.parse_args()
    if not args.data.is_dir():
        parser.error("Download SciFact first (see README)")
    _, _, held = compare.sample(args.data)
    if SETTINGS != compare.read(compare.OUT / "luna-low-settings.json"):
        parser.error("Luna settings differ from the recorded configuration")
    if args.run:
        print(json.dumps(run(held, pilot.ROOT / "results/luna-low"), indent=2))
    else:
        print(f"Validated {len(held)} pairs and settings offline. Add --run to call OpenAI.")


if __name__ == "__main__":
    try:
        main()
    except HTTPError as exc:
        sys.exit(f"OpenAI HTTP {exc.code}. Run again to resume.")
    except (TimeoutError, URLError, ConnectionError):
        sys.exit("Connection failed. Run again to resume.")
    except (KeyboardInterrupt, EOFError, getpass.GetPassWarning):
        sys.exit("Cancelled")
    except RuntimeError as exc:
        sys.exit(str(exc))
