# Does the cited abstract support the claim?

Five models classified the same **90 claim–abstract pairs** from [SciFact](https://github.com/allenai/scifact). Each saw the claim and one full abstract. The question was whether the abstract supports the claim, contradicts it, or provides insufficient evidence (`NEI`). Retrieval and answer generation were outside the pilot.

**Jev, TypeSafe's System One model, handled 84 of 90 checks automatically.** Of those, 76 matched the reference (90.5%). For a system that publishes a citation whenever Jev confirms it, a different number matters. Only **24 of its 28 automatic confirmations** matched the reference (85.7%).

[All 90 predictions side by side](runs/comparison/pairs.csv) · [Five-model results](runs/comparison/report.json) · [Prompts and labels](runs/scifact-v1/protocol.json)

## Results on all 90 pairs

| Model | Correct | Accuracy | Macro F1 | Median | p95 | API cost per 1,000 |
|---|---:|---:|---:|---:|---:|---:|
| [Jev 1.14](runs/scifact-v1/jev-settings.json) | 79 | 87.8% | 0.8768 | 406 ms | 720 ms | $0.03174 |
| [Gemma 4 12B](runs/scifact-v1/baseline-settings.json) | 81 | 90.0% | 0.9000 | 1,470 ms | 4,729 ms | Local |
| [Qwen 3.6 36B](runs/comparison/qwen36-36b-settings.json) | 78 | 86.7% | 0.8663 | 1,483 ms | 3,654 ms | Local |
| [Qwen 3.5 4B](runs/comparison/qwen35-4b-settings.json) | 53 | 58.9% | 0.5375 | 417 ms | 888 ms | Local |
| [GPT-6 Luna, low](runs/comparison/luna-low-settings.json) | 69 | 76.7% | 0.7713 | 1,525 ms | 2,997 ms | $0.07204 |

Jev and Gemma formed the [original pilot](runs/scifact-v1/README.md). The Qwen and Luna runs were exploratory follow-ups after the pilot results were known. All five runs used the original [frozen sample](runs/scifact-v1/manifest.json). A gap of two or three answers on this small, balanced sample gives little basis for ranking models in production.

## Which errors matter?

The first three columns count correct decisions out of 30 per reference class. The last column measures the fraction of all `SUPPORTS` predictions that were correct, before any review policy.

| Model | SUPPORTS | REFUTES | NEI | Correct confirmations |
|---|---:|---:|---:|---:|
| Jev 1.14 | 25 | 29 | 25 | 25/29 (86.2%) |
| Gemma 4 12B | 25 | 28 | 28 | 25/28 (89.3%) |
| Qwen 3.6 36B | 29 | 23 | 26 | 29/37 (78.4%) |
| Qwen 3.5 4B | 22 | 5 | 26 | 22/35 (62.9%) |
| GPT-6 Luna, low | 18 | 23 | 28 | 18/19 (94.7%) |

Luna confirmed 19 pairs and got 18 right. It also chose `NEI` on 12 supported claims and seven refuted claims. Qwen 3.6 found 29 of the 30 supported claims, but eight of its 37 confirmations were incorrect.

**How we defined NEI.** We considered only documents cited by each claim's source sentence. [SciFact](https://github.com/allenai/scifact/blob/master/doc/data.md) supplies support or contradiction annotations for documents with marked evidence. We assigned `NEI` to a cited document with no evidence entry for that claim. The sample includes 30 of 130 such pairs in the labeled dev split. Missing annotations can also reflect annotation gaps. `NEI` is a scored decision. Review is a separate action.

## When should Jev defer?

We selected the lowest confidence threshold that accepted at least 12 of [45 tuning pairs](runs/scifact-v1/jev-tune.json) with at least 90% accuracy across all three labels. The threshold of **0.66** accepted 41 pairs, with 37 correct. We froze it before running Jev on the 90 evaluation pairs.

- **Coverage** was 84/90 (93.3%). Of the 84 automatic decisions, 76 were correct. One additional error would put selective accuracy below 90%.
- **Review** caught three of Jev's 11 errors in [six flagged pairs](runs/scifact-v1/review.json). The other eight errors included all four incorrect confirmations.
- **Same subset** — Jev and Gemma each got 76 of the 84 accepted pairs right. On the six flagged pairs, Gemma got five right and Jev got three.

For example, claim 597 concerns a fall in incidence. One abstract discusses falling mortality. Jev and Luna both chose `NEI`, and Jev routed the pair to review at 0.51. A second abstract addresses incidence directly. Both models chose `SUPPORTS`, and Jev scored it 0.98. We kept SciFact's `SUPPORTS` reference for both pairs.

## Verify the results offline

Python 3.10+ on macOS or Linux, standard library only. No keys, downloads or model calls are needed.

```sh
python3 compare.py
python3 -m unittest -q test_eval.py test_comparison.py
```

`compare.py` checks the pair IDs, reference labels, model IDs and costs, recalculates the Jev threshold and all five scores, then compares them with the published JSON and CSV. Use `python3 compare.py --write` to regenerate the two files. The original `python3 eval.py score` command still scores just Jev and Gemma.

<details>
<summary>Sampling, prompts, timing and cost</summary>

- Seed 42 selected 30 pairs per class from labeled dev (83 claims, 86 abstracts) and 15 per class from train for tuning. The two subsets share no claim or document IDs. An individual claim can cite several abstracts. Metrics count pairs.
- Jev used a probability-bearing choice question. All four language models received the same three-way prompt and returned A, B or C. Any other output counts as an error. All 450 held-out predictions were valid. Macro F1 averages the three per-class F1 scores.
- The local models used Ollama 0.40.21 with Q4_K_M weights, temperature 0 and reasoning effort `none` on an Apple M4 Max with 36 GiB memory. The model links above record the digests. The OpenAI API returned `gpt-6-luna` with no dated snapshot ID. We used reasoning effort `low` and omitted temperature. No Luna output hit the 2,048-token limit.
- Timings measure individual client requests and include network time for hosted models. Local compute costs were unmeasured. API estimates scale the 90 held-out calls to 1,000 and exclude tuning and human review.
- [Jev](https://docs.typesafe.ai/models) used 68,014 input tokens at $0.042 per million, about $0.00286 total. [Luna](https://developers.openai.com/api/docs/models/gpt-6-luna) used 39,009 uncached input tokens and 5,165 output tokens at $0.10 and $0.50 per million respectively, about $0.00648 total. These are estimates at the recorded rates.

</details>

<details>
<summary>Reconstruct the dataset and run fresh predictions</summary>

Download the [official SciFact release](https://github.com/allenai/scifact) and confirm the hashes and selection against the published manifest.

```sh
curl -fL https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz -o data.tar.gz
tar -xzf data.tar.gz data/corpus.jsonl data/claims_train.jsonl data/claims_dev.jsonl
python3 compare.py --data data
```

For the local runs, start Ollama with the recorded weights installed. The commands below check the installed digest before inference. Results go to separate ignored directories.

```sh
run_local() {
  revision=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["revision"])' "$2") || return 1
  python3 eval.py baseline --baseline-url http://127.0.0.1:11434/v1 \
    --baseline-model "$1" --baseline-revision "$revision" \
    --baseline-reasoning-effort none --output "results/$3"
}
run_local gemma4:12b runs/scifact-v1/baseline-settings.json gemma
run_local qwen3.6:latest runs/comparison/qwen36-36b-settings.json qwen36
run_local qwen3.5:4b runs/comparison/qwen35-4b-settings.json qwen35
```

The following commands send public SciFact pairs to the respective providers and may incur charges. Use the hidden prompts, set `TYPESAFE_API_KEY` and `OPENAI_API_KEY` in the environment, or fill in a local copy of [.env.example](.env.example) named `.env`. Repeat a command to resume. Keep real keys out of Git.

```sh
python3 eval.py jev --output results/jev
python3 luna.py --run
```

The Luna runner writes to `results/luna-low`. Running `python3 luna.py` without `--run` only checks the sample and settings. Live answers can change over time.

</details>
