# SciFact verification results

Partial run. Comparison pending.

Jev tuning 0/45 · Jev evaluation 0/90 · Baseline evaluation 90/90

| Model | Correct | Accuracy | Macro F1 | p50 | p95 | USD per 1,000 checks |
|---|---:|---:|---:|---:|---:|---:|
| gemma4:12b | 81/90 | 90.0% | 0.9000 | 1470 ms | 4729 ms | $0 API fee, compute unmeasured |

## Errors by reference label

| Model | Reference | SUPPORTS | REFUTES | NEI | Invalid |
|---|---|---:|---:|---:|---:|
| gemma4:12b | SUPPORTS | 25 | 1 | 4 | 0 |
| gemma4:12b | REFUTES | 1 | 28 | 1 | 0 |
| gemma4:12b | NEI | 2 | 0 | 28 | 0 |

Rows show the reference label. Columns show the predicted label.

See the [protocol](protocol.json), [sample](manifest.json) and [full metrics](report.json).

## Selected disagreements

- **Baseline · claim 100, document 4381486.** The abstract explicitly states that all HSCs segregate their chromosomes randomly. Gemma returned REFUTES for a claim that repeats that finding.
- **Baseline · claim 1221, document 19736671.** The evidence distinguishes shared mutations from non-shared mutations with different signatures. Gemma accepted a broad claim of similarity. The reference label is REFUTES.
- **Baseline · claim 514, document 16256507.** The claim specifies a vitamin D level above 75 nmol/L. The study grouped participants at different cutoffs. Gemma returned SUPPORTS, while the reference is NEI.
- **Baseline · claim 597, document 12779444.** The annotated passage describes falling mortality. The claim refers to incidence. Gemma returned NEI. The difference between the two outcomes makes the SUPPORTS label worth reviewing.
- **Baseline · claim 385, document 9767444.** The abstract describes epigenetic drugs changing the tumor immune microenvironment in mice. It has no evidence entry for this claim, which yields NEI under this protocol. Gemma predicted SUPPORTS. This pair may reflect an annotation gap.
