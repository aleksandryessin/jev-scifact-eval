# Claim verification on SciFact

How often can Jev decide whether a retrieved source supports a claim, and how many checks still need human review? This pilot gives Jev 1.14 and Gemma 4 12B the same claim and full abstract. Each chooses `SUPPORTS`, `REFUTES` or `NEI` (not enough evidence).

## Results

**Gemma matched the reference label on 81 of 90 held-out pairs (90.0%).** The Jev run is pending. Automatic coverage and accuracy on accepted decisions will be available after that run.

| Model | Accuracy | Macro F1 | Median latency | p95 latency | Cost per 1,000 checks |
|---|---:|---:|---:|---:|---|
| Gemma 4 12B, local | 81/90 | 0.9000 | 1.47 s | 4.73 s | $0 API fee, compute unmeasured |
| Jev 1.14 | Pending | — | — | — | — |

Five of Gemma’s nine disagreements involved claims labeled `SUPPORTS`. Four of those received `NEI`. Some disagreements warrant a second look at the labels. For instance, claim 597 concerns incidence while its annotated evidence discusses mortality. The scores use the original labels. [Confusion matrix and five examples](runs/scifact-v1/README.md)

## Verify the numbers offline

Run these commands from the repository root with Python 3.10+ on macOS or Linux. Both use the standard library and require only the checked-in files.

```sh
python3 -m unittest -v test_eval.py
python3 eval.py score
```

The evaluator checks each prediction against the frozen [manifest](runs/scifact-v1/manifest.json) and rebuilds the [report](runs/scifact-v1/report.json). If the source files are present, it checks their SHA-256 hashes and repeats the selection.

## Run the experiment

Download the [official SciFact release](https://github.com/allenai/scifact) and extract the three files used by the evaluator.

```sh
curl -fL https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz -o data.tar.gz
tar -xzf data.tar.gz data/corpus.jsonl data/claims_train.jsonl data/claims_dev.jsonl
python3 eval.py prepare
python3 eval.py run
```

`run` resumes the archived sample and reuses the saved Gemma predictions. Enter the TypeSafe key at the hidden prompt, set `TYPESAFE_API_KEY` in your environment, or copy [.env.example](.env.example) to a local `.env` and fill in the value. Shell values take precedence. Each successful answer is saved before the next request.

For a separate run of both models, start Ollama with `gemma4:12b` installed and use `python3 eval.py run --output results/fresh`. The [recorded baseline](runs/scifact-v1/baseline-settings.json) used Ollama 0.40.21, Q4_K_M quantization, temperature 0 and reasoning effort `none` on an Apple M4 Max with 36 GiB of memory. Check the full digest against your installation before comparing runs.

## Evaluation protocol

- **Sample.** Seed 42 selects 15 pairs per label from train for tuning and 30 per label from labeled dev for evaluation. The two subsets share no claim or document IDs. Within a subset, one claim can cite several documents. A cited abstract without an evidence annotation receives `NEI`. [SciFact annotations](https://github.com/allenai/scifact/blob/master/doc/data.md)
- **Prompts.** Both models see only the claim and abstract. Jev uses a choice question and returns a probability for its decision. Gemma returns a letter mapped to the same three labels. Invalid replies count as errors. [Exact instructions and mapping](runs/scifact-v1/protocol.json)
- **Review policy.** Before evaluating Jev on dev, choose the threshold with the most accepted tuning pairs among those with at least 12 accepted and at least 90% correct. Accept predictions at or above the threshold, including confident `NEI` decisions. If no threshold qualifies, route every pair to review. The file `review.json` lists the pairs requiring review once Jev finishes.
- **Metrics.** Coverage is the share of all held-out checks accepted automatically. Selective accuracy is the fraction correct among those accepted. The report also gives precision for accepted `SUPPORTS` predictions. Held-out accuracy can fall below the tuning target.
- **Timing and cost.** Latency includes retries and, for Jev, network time. The cost estimate uses reported input tokens at $0.042 per million for `jev-1.14.0`, scaled to 1,000 held-out checks. Failed requests may incur additional charges. [TypeSafe pricing](https://docs.typesafe.ai/models)

This balanced sample measures agreement on supplied abstracts. Estimating performance on client traffic requires its actual class mix and retrieval results.
