# Claim verification on SciFact

When an AI answer cites a paper, does the abstract back up the claim? This pilot gives Jev 1.14 and Gemma 4 12B the same claim and abstract. Each chooses `SUPPORTS`, `REFUTES` or `NEI` (not enough evidence).

## Results

**Jev handled 84 of 90 checks automatically (93.3% coverage).** Of those 84 decisions, 76 matched the reference label (90.5%). The [six checks routed to review](runs/scifact-v1/review.json) contained three of Jev’s 11 errors. Eight errors passed the threshold.

The 90% target applied to automatic decisions across all three labels. For a system that publishes a citation whenever Jev says `SUPPORTS`, the relevant precision was **24/28 (85.7%)**. All four incorrect confirmations passed the threshold.

| Model | Accuracy | Macro F1 | Median latency | p95 latency | Cost per 1,000 checks |
|---|---:|---:|---:|---:|---|
| Jev 1.14, API | 79/90 (87.8%) | 0.8768 | 0.41 s | 0.72 s | $0.03174 |
| Gemma 4 12B, local | 81/90 (90.0%) | 0.9000 | 1.47 s | 4.73 s | $0 API fee, compute unmeasured |

On the 84 pairs Jev accepted, each model scored 76/84. On the six pairs Jev flagged, Gemma got five right and Jev got three. The two-answer gap comes entirely from that small subset. The latency figures describe a remote API and a local model on the hardware below.

Claim 597 illustrates why the source matters. For an abstract about falling mortality, both models returned `NEI` on a claim about falling incidence. Jev assigned 0.51 and routed it to review. A second abstract reported incidence directly. Both models chose `SUPPORTS`, and Jev assigned 0.98. SciFact labels both pairs as supported. We kept both reference labels. [Confusion matrices and selected disagreements](runs/scifact-v1/README.md)

## Verify the numbers offline

Run these commands from the repository root with Python 3.10+ on macOS or Linux. Both use the standard library and require only the checked-in files.

```sh
python3 -m unittest -v test_eval.py
python3 eval.py score
```

The evaluator checks each prediction against the frozen [manifest](runs/scifact-v1/manifest.json) and rebuilds the [report](runs/scifact-v1/report.json). If the source files are present, it checks their SHA-256 hashes and repeats the selection.

## Run the experiment

For a fresh comparison, start Ollama with `gemma4:12b` installed. Download the [official SciFact release](https://github.com/allenai/scifact) and use a separate output directory.

```sh
curl -fL https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz -o data.tar.gz
tar -xzf data.tar.gz data/corpus.jsonl data/claims_train.jsonl data/claims_dev.jsonl
python3 eval.py prepare --output results/fresh
python3 eval.py run --output results/fresh
```

Enter the TypeSafe key at the hidden prompt, set `TYPESAFE_API_KEY` in your environment, or copy [.env.example](.env.example) to a local `.env` and fill in the value. Shell values take precedence. Each successful answer is saved before the next request. Repeat the same command to resume.

The [recorded baseline](runs/scifact-v1/baseline-settings.json) used Ollama 0.40.21, Q4_K_M quantization, temperature 0 and reasoning effort `none` on an Apple M4 Max with 36 GiB of memory. Check the full digest against your installation before comparing runs.

## Evaluation protocol

- **Sample.** Seed 42 selects 15 pairs per label from train for tuning and 30 per label from labeled dev for evaluation. The two subsets share no claim or document IDs. Within a subset, one claim can cite several documents. A cited abstract without an evidence annotation receives `NEI`. [SciFact annotations](https://github.com/allenai/scifact/blob/master/doc/data.md)
- **Prompts.** Both models see only the claim and abstract. Jev uses a choice question and returns a probability for its decision. Gemma returns a letter mapped to the same three labels. Invalid replies count as errors. [Exact instructions and mapping](runs/scifact-v1/protocol.json)
- **Review policy.** We chose the threshold with the most accepted [tuning pairs](runs/scifact-v1/jev-tune.json) subject to at least 12 accepted and 90% correct. The threshold of 0.66 accepted 41 of 45 tuning pairs, with 37 correct. We fixed it before the [held-out run](runs/scifact-v1/jev-held-out.json). A probability of at least 0.66 accepts any label, including `NEI`.
- **Metrics.** Coverage is the share of all held-out checks accepted automatically. Selective accuracy is the fraction correct among those accepted. The report also gives precision for accepted `SUPPORTS` predictions. Held-out accuracy can fall below the tuning target.
- **Timing and cost.** Client latency includes network time for Jev. All calls succeeded on the first attempt. Jev reported 68,014 input tokens for the 90 held-out checks. At the recorded rate of $0.042 per million input tokens for `jev-1.14.0`, the estimated API cost was $0.00286 for those checks. The table scales that figure to 1,000 and excludes tuning and human review. [TypeSafe pricing](https://docs.typesafe.ai/models)

The 90 pairs cover 83 claims and 86 abstracts. One more error among the 84 accepted decisions would put selective accuracy below 90%. The small, balanced sample gives a pilot estimate. A production decision needs validation on the intended traffic and its class mix.
